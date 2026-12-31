use std::fs;
use std::io::Write;

/// Convert IEEE-754 binary16 (fp16) to f32.
/// Supports normal, subnormal, zero, inf, nan.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as f32;
    let exponent = ((bits >> 10) & 0x1F) as i32;
    let mantissa = bits & 0x3FF;

    if exponent == 0 {
        if mantissa == 0 {
            return if sign == 1.0 { -0.0 } else { 0.0 };
        }
        // subnormal
        let m = mantissa as f32 / 1024.0;
        return if sign == 1.0 { -m } else { m } * 2.0f32.powf(-14.0);
    }

    if exponent == 0x1F {
        if mantissa == 0 {
            return if sign == 1.0 { f32::NEG_INFINITY } else { f32::INFINITY };
        }
        return f32::NAN;
    }

    let exp = exponent - 15;
    let m = 1.0 + mantissa as f32 / 1024.0;
    let val = m * 2.0f32.powf(exp as f32);
    if sign == 1.0 { -val } else { val }
}

/// Int8 weight relation: per-row fp16 scales + dim×dim i8 row-major weights.
pub struct Int8Relation {
    pub dim: usize,
    pub scales: Vec<f32>,
    pub weights: Vec<i8>, // length = dim * dim, row-major
}

impl Int8Relation {
    /// Load a single relation from a byte slice.
    pub fn load_from_bytes(bytes: &[u8], dim: usize) -> Self {
        let scales_bytes = dim * 2;
        let weights_bytes = dim * dim;
        assert_eq!(bytes.len(), scales_bytes + weights_bytes, "relation slice size mismatch");

        let scales_raw = &bytes[..scales_bytes];
        let weights_raw = &bytes[scales_bytes..];

        let mut scales = Vec::with_capacity(dim);
        for i in 0..dim {
            let bits = u16::from_le_bytes([scales_raw[i * 2], scales_raw[i * 2 + 1]]);
            scales.push(f16_to_f32(bits));
        }

        let mut weights = Vec::with_capacity(weights_bytes);
        for b in weights_raw {
            weights.push(*b as i8);
        }

        Self { dim, scales, weights }
    }

    /// Load all relations from weights_int8.bin.
    pub fn load_all(path: &str) -> (Vec<Self>, usize, usize) {
        let data = fs::read(path).expect("Failed to read weights file");
        assert!(data.len() >= 8, "weights file too small for header");

        let num_rel = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;

        let scales_bytes = dim * 2;
        let weights_bytes = dim * dim;
        let relation_size = scales_bytes + weights_bytes;

        let mut relations = Vec::with_capacity(num_rel);
        for r in 0..num_rel {
            let offset = 8 + r * relation_size;
            assert!(offset + relation_size <= data.len(), "weights file truncated");
            let slice = &data[offset..offset + relation_size];
            relations.push(Self::load_from_bytes(slice, dim));
        }

        (relations, num_rel, dim)
    }
}

/// Entity bank: L2-normalized f32 vectors.
pub struct EntityBank {
    pub num_entities: usize,
    pub dim: usize,
    pub vectors: Vec<Vec<f32>>, // length = num_entities, each len = dim
}

impl EntityBank {
    pub fn load(path: &str) -> Self {
        let data = fs::read(path).expect("Failed to read bank file");
        assert!(data.len() >= 8, "bank file too small for header");

        let num_entities = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;

        let mut vectors = Vec::with_capacity(num_entities);
        let entity_stride = dim * 4;

        for e in 0..num_entities {
            let offset = 8 + e * entity_stride;
            assert!(offset + entity_stride <= data.len(), "bank file truncated");
            let mut vec = Vec::with_capacity(dim);
            for d in 0..dim {
                let val = f32::from_le_bytes(
                    data[offset + d * 4..offset + d * 4 + 4].try_into().unwrap()
                );
                vec.push(val);
            }
            vectors.push(vec);
        }

        Self { num_entities, dim, vectors }
    }

    /// Create from pre-loaded vectors.
    pub fn new(vectors: Vec<Vec<f32>>) -> Self {
        let num_entities = vectors.len();
        let dim = vectors.first().map(|v| v.len()).unwrap_or(0);
        Self { num_entities, dim, vectors }
    }

    /// Get entity vector by index.
    #[inline]
    pub fn get(&self, idx: usize) -> &[f32] {
        &self.vectors[idx]
    }

    /// Total memory footprint in KB.
    pub fn size_kb(&self) -> f64 {
        (self.num_entities * self.dim * 4) as f64 / 1024.0
    }

    /// Serialize the bank to a byte buffer in the original on-disk format:
    /// [u32 num_entities][u32 dim][f32 × num_entities × dim] (little-endian).
    #[allow(dead_code)]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.num_entities * self.dim * 4);
        out.extend_from_slice(&(self.num_entities as u32).to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        for vec in &self.vectors {
            for val in vec {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        out
    }

    /// Write the entity bank with the header padded to a 4,096-byte boundary.
    /// Layout: [u32 num_entities][u32 dim][padding to 4096][f32 vectors...].
    /// This places the vector payload at a page-aligned offset, ready for future
    /// O_DIRECT / io_uring page streaming.
    /// Returns the byte offset where the vector payload starts (always 4096).
    #[allow(dead_code)]
    pub fn write_bank_aligned(&self, path: &str) -> std::io::Result<usize> {
        const ALIGN: usize = 4096;

        let mut header = Vec::with_capacity(8);
        header.extend_from_slice(&(self.num_entities as u32).to_le_bytes());
        header.extend_from_slice(&(self.dim as u32).to_le_bytes());

        // Pad header (incl. original 8-byte header) up to 4,096 bytes
        let padding = ALIGN - (header.len() % ALIGN);
        // header.len() is 8 < 4096, so padding fills 8..4096
        header.extend(std::iter::repeat(0u8).take(padding));

        let payload_offset = header.len(); // == 4096
        debug_assert_eq!(payload_offset, ALIGN);

        let mut file = fs::File::create(path)?;
        file.write_all(&header)?;
        for vec in &self.vectors {
            for val in vec {
                file.write_all(&val.to_le_bytes())?;
            }
        }
        file.flush()?;

        Ok(payload_offset)
    }

    /// Load an entity bank written by `write_bank_aligned`.
    /// Returns the bank and the byte offset where the vector payload starts (4096).
    #[allow(dead_code)]
    pub fn load_bank_aligned(path: &str) -> std::io::Result<(Self, usize)> {
        const ALIGN: usize = 4096;

        let data = fs::read(path)?;

        assert!(data.len() >= 8, "aligned bank file too small for header");
        let num_entities = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;

        // Vector payload starts at the 4,096-byte page boundary
        let payload_offset = ALIGN;
        assert!(
            payload_offset + num_entities * dim * 4 <= data.len(),
            "aligned bank file truncated"
        );

        let mut vectors = Vec::with_capacity(num_entities);
        let entity_stride = dim * 4;
        for e in 0..num_entities {
            let offset = payload_offset + e * entity_stride;
            let mut vec = Vec::with_capacity(dim);
            for d in 0..dim {
                let val = f32::from_le_bytes(
                    data[offset + d * 4..offset + d * 4 + 4].try_into().unwrap(),
                );
                vec.push(val);
            }
            vectors.push(vec);
        }

        Ok((Self { num_entities, dim, vectors }, payload_offset))
    }
}

/// Golden query: start entity + relation sequence + expected entities.
pub struct GoldenQuery {
    pub start_id: usize,
    pub rel_ids: Vec<usize>,
    pub expected: Vec<usize>,
}

impl GoldenQuery {
    pub fn load_all(path: &str) -> (Vec<Self>, usize, usize) {
        let data = fs::read(path).expect("Failed to read queries file");
        assert!(data.len() >= 8, "queries file too small for header");

        let num_queries = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let num_hops = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;

        let stride = 4 + num_hops * 4 + num_hops * 4;
        let mut queries = Vec::with_capacity(num_queries);

        for q in 0..num_queries {
            let offset = 8 + q * stride;
            assert!(offset + stride <= data.len(), "queries file truncated");

            let start_id = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;

            let mut rel_ids = Vec::with_capacity(num_hops);
            for h in 0..num_hops {
                let o = offset + 4 + h * 4;
                rel_ids.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize);
            }

            let mut expected = Vec::with_capacity(num_hops);
            for h in 0..num_hops {
                let o = offset + 4 + num_hops * 4 + h * 4;
                expected.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize);
            }

            queries.push(Self { start_id, rel_ids, expected });
        }

        (queries, num_queries, num_hops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_write_load_bank_aligned_roundtrip() {
        // Load original bank
        let bank = EntityBank::load("test_bank.bin");
        
        // Write to aligned temp file
        let temp_path = "test_bank_aligned.bin";
        let payload_offset = bank.write_bank_aligned(temp_path).expect("write aligned failed");
        assert_eq!(payload_offset, 4096, "payload must start at 4 KB boundary");
        
        // Verify file size and alignment
        let data = fs::read(temp_path).expect("read aligned failed");
        assert!(data.len() >= 4096, "file must be at least 4096 bytes");
        
        // Load back from aligned file
        let (loaded_bank, loaded_offset) = EntityBank::load_bank_aligned(temp_path).expect("load aligned failed");
        assert_eq!(loaded_offset, 4096, "load must report 4 KB offset");
        
        // Verify num_entities and dim match
        assert_eq!(loaded_bank.num_entities, bank.num_entities);
        assert_eq!(loaded_bank.dim, bank.dim);
        
        // Verify all vectors match exactly
        for e in 0..bank.num_entities {
            let orig = bank.get(e);
            let loaded = loaded_bank.get(e);
            for d in 0..bank.dim {
                assert!(
                    (orig[d] - loaded[d]).abs() < 1e-7,
                    "mismatch at entity {} dim {}: {} vs {}",
                    e, d, orig[d], loaded[d]
                );
            }
        }
        
        // Clean up
        fs::remove_file(temp_path).ok();
    }
}