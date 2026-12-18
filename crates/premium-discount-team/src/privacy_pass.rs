//! Anonymous per-epoch tokens using a small Ristretto OPRF.
//!
//! The issuer evaluates a blinded point and never sees the client serial. The
//! resulting token is deterministic for `(issuer key, epoch, serial)`, allowing
//! the L2 coordinator to deduplicate submissions without learning a stable
//! cross-epoch identity.

use curve25519_dalek::constants::RISTRETTO_BASEPOINT_POINT;
use curve25519_dalek::ristretto::{CompressedRistretto, RistrettoPoint};
use curve25519_dalek::scalar::Scalar;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha512};
use subtle::ConstantTimeEq;

#[derive(Debug, Clone)]
pub struct Issuer {
    epoch: u64,
    key: Scalar,
    public: RistrettoPoint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindedRequest {
    pub epoch: u64,
    pub blinded: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct BlindState {
    epoch: u64,
    serial: String,
    blind: Scalar,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindedEvaluation {
    pub evaluated: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnonymousToken {
    pub epoch: u64,
    pub serial: String,
    pub mac: [u8; 32],
}

impl Issuer {
    pub fn new(epoch: u64, key_bytes: [u8; 32]) -> Self {
        let key = Scalar::from_bytes_mod_order(key_bytes);
        let public = RISTRETTO_BASEPOINT_POINT * key;
        Self { epoch, key, public }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn public_compressed(&self) -> [u8; 32] {
        self.public.compress().to_bytes()
    }

    pub fn evaluate(&self, request: &BlindedRequest) -> Option<BlindedEvaluation> {
        if request.epoch != self.epoch {
            return None;
        }
        let point = CompressedRistretto(request.blinded).decompress()?;
        let evaluated = (point * self.key).compress().to_bytes();
        Some(BlindedEvaluation { evaluated })
    }

    pub fn verify(&self, token: &AnonymousToken) -> bool {
        if token.epoch != self.epoch || token.serial.is_empty() {
            return false;
        }
        let expected = token_mac(self.epoch, &token.serial, &self.key);
        expected.ct_eq(&token.mac).into()
    }
}

fn hash_to_point(epoch: u64, serial: &str) -> RistrettoPoint {
    let mut hasher = Sha512::new();
    hasher.update(b"org-xsd-privacy-pass-v1\0");
    hasher.update(epoch.to_be_bytes());
    hasher.update([0]);
    hasher.update(serial.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 64];
    bytes.copy_from_slice(&digest);
    RistrettoPoint::from_uniform_bytes(&bytes)
}

fn token_mac(epoch: u64, serial: &str, key: &Scalar) -> [u8; 32] {
    let evaluated = (hash_to_point(epoch, serial) * key).compress();
    let mut hasher = Sha256::new();
    hasher.update(b"org-xsd-token-v1\0");
    hasher.update(epoch.to_be_bytes());
    hasher.update([0]);
    hasher.update(serial.as_bytes());
    hasher.update([0]);
    hasher.update(evaluated.as_bytes());
    hasher.finalize().into()
}

impl BlindedRequest {
    pub fn blind(
        epoch: u64,
        serial: impl Into<String>,
        rng: &mut (impl RngCore + rand::CryptoRng),
    ) -> (Self, BlindState) {
        let serial = serial.into();
        let blind = Scalar::random(rng);
        let point = hash_to_point(epoch, &serial) * blind;
        (
            Self {
                epoch,
                blinded: point.compress().to_bytes(),
            },
            BlindState { epoch, serial, blind },
        )
    }
}

impl BlindState {
    pub fn finalize(&self, evaluation: &BlindedEvaluation) -> Option<AnonymousToken> {
        let point = CompressedRistretto(evaluation.evaluated).decompress()?;
        let unblinded = (point * self.blind.invert()).compress();
        let mut hasher = Sha256::new();
        hasher.update(b"org-xsd-token-v1\0");
        hasher.update(self.epoch.to_be_bytes());
        hasher.update([0]);
        hasher.update(self.serial.as_bytes());
        hasher.update([0]);
        hasher.update(unblinded.as_bytes());
        Some(AnonymousToken {
            epoch: self.epoch,
            serial: self.serial.clone(),
            mac: hasher.finalize().into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn independently_blinded_requests_produce_same_verifiable_token() {
        let issuer = Issuer::new(7, [9u8; 32]);
        let mut rng1 = StdRng::seed_from_u64(1);
        let mut rng2 = StdRng::seed_from_u64(2);
        let (request1, state1) = BlindedRequest::blind(7, "member-a", &mut rng1);
        let (request2, state2) = BlindedRequest::blind(7, "member-a", &mut rng2);
        assert_ne!(request1.blinded, request2.blinded);
        let eval1 = issuer.evaluate(&request1).unwrap();
        let eval2 = issuer.evaluate(&request2).unwrap();
        let token1 = state1.finalize(&eval1).unwrap();
        let token2 = state2.finalize(&eval2).unwrap();
        assert_eq!(token1, token2);
        assert!(issuer.verify(&token1));
    }

    #[test]
    fn serial_epoch_and_mac_are_bound() {
        let issuer = Issuer::new(7, [9u8; 32]);
        let mut rng = StdRng::seed_from_u64(3);
        let (request, state) = BlindedRequest::blind(7, "member-a", &mut rng);
        let token = state.finalize(&issuer.evaluate(&request).unwrap()).unwrap();
        let mut wrong_serial = token.clone();
        wrong_serial.serial = "member-b".into();
        assert!(!issuer.verify(&wrong_serial));
        let mut wrong_epoch = token.clone();
        wrong_epoch.epoch = 8;
        assert!(!issuer.verify(&wrong_epoch));
        let mut wrong_mac = token;
        wrong_mac.mac[0] ^= 1;
        assert!(!issuer.verify(&wrong_mac));
        assert!(Issuer::new(8, [9u8; 32]).evaluate(&request).is_none());
    }
}