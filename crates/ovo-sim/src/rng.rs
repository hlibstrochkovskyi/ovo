use rand::RngCore;
use rand_chacha::ChaCha8Rng;
use rand::SeedableRng;

#[derive(Clone, Debug)]
pub struct DeterministicRng {
    inner: ChaCha8Rng,
}

impl DeterministicRng {
    pub fn from_key(global_seed: u64, stream_id: u64, entity_id: u64) -> Self {
        let mut s = [0u8; 32];
        let a = splitmix64(global_seed ^ 0x9e3779b97f4a7c15);
        let b = splitmix64(stream_id.wrapping_add(a));
        let c = splitmix64(entity_id.wrapping_add(b));
        let d = splitmix64(a ^ b ^ c);
        s[0..8].copy_from_slice(&a.to_le_bytes());
        s[8..16].copy_from_slice(&b.to_le_bytes());
        s[16..24].copy_from_slice(&c.to_le_bytes());
        s[24..32].copy_from_slice(&d.to_le_bytes());
        Self {
            inner: ChaCha8Rng::from_seed(s),
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = self.inner.next_u32() >> 8;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    #[inline]
    pub fn range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
