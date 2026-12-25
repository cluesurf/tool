// Rust cryptographic and HTML sanitization runtime shim for `@tool/security`.
// Prepended via `bind security-crypto, name 'global:security-crypto'`.
mod security_crypto {
    use base64::Engine;
    use subtle::ConstantTimeEq;

    fn encode_hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            out.push_str(&format!("{:02x}", b));
        }
        out
    }

    fn is_strict_base64url(segment: &str) -> bool {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    }

    fn expected_alg_name(algorithm: jsonwebtoken::Algorithm) -> &'static str {
        match algorithm {
            jsonwebtoken::Algorithm::HS256 => "HS256",
            jsonwebtoken::Algorithm::RS256 => "RS256",
            jsonwebtoken::Algorithm::EdDSA => "EdDSA",
            _ => "",
        }
    }

    fn verify_jwt_with_key(
        token: &str,
        key: &jsonwebtoken::DecodingKey,
        algorithm: jsonwebtoken::Algorithm,
        now_seconds: i64,
    ) -> String {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 3 || parts[0].is_empty() || parts[1].is_empty() || parts[2].is_empty() {
            return "{\"ok\":false,\"error\":\"malformed-jwt-segments\"}".to_string();
        }
        if !is_strict_base64url(parts[0])
            || !is_strict_base64url(parts[1])
            || !is_strict_base64url(parts[2])
        {
            return "{\"ok\":false,\"error\":\"invalid-base64url-encoding\"}".to_string();
        }
        let header_bytes = match base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(parts[0]) {
            Ok(b) => b,
            Err(_) => return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}".to_string(),
        };
        let header_val: serde_json::Value = match serde_json::from_slice(&header_bytes) {
            Ok(v) => v,
            Err(_) => return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}".to_string(),
        };
        let header_obj = match header_val.as_object() {
            Some(obj) => obj,
            None => return "{\"ok\":false,\"error\":\"invalid-jwt-header\"}".to_string(),
        };
        if header_obj.contains_key("crit") {
            return "{\"ok\":false,\"error\":\"unsupported-critical-header\"}".to_string();
        }
        let expected_alg = expected_alg_name(algorithm);
        if header_obj.get("alg").and_then(|v| v.as_str()) != Some(expected_alg) {
            return "{\"ok\":false,\"error\":\"algorithm-mismatch\"}".to_string();
        }
        let payload_bytes = match base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(parts[1])
        {
            Ok(b) => b,
            Err(_) => return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}".to_string(),
        };
        let payload_check: serde_json::Value = match serde_json::from_slice(&payload_bytes) {
            Ok(v) => v,
            Err(_) => return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}".to_string(),
        };
        if !payload_check.is_object() {
            return "{\"ok\":false,\"error\":\"invalid-jwt-payload\"}".to_string();
        }

        let mut validation = jsonwebtoken::Validation::new(algorithm);
        validation.validate_exp = false;
        validation.validate_nbf = false;
        validation.required_spec_claims.clear();
        match jsonwebtoken::decode::<serde_json::Value>(token, key, &validation) {
            Ok(data) => {
                let claims_obj = match data.claims.as_object() {
                    Some(obj) => obj,
                    None => return "{\"ok\":false,\"error\":\"invalid-jwt-payload\"}".to_string(),
                };
                let now = now_seconds as f64;
                if let Some(exp_val) = claims_obj.get("exp") {
                    match exp_val.as_f64() {
                        Some(exp) if exp.is_finite() => {
                            if now >= exp {
                                return "{\"ok\":false,\"error\":\"token-expired\"}".to_string();
                            }
                        }
                        _ => return "{\"ok\":false,\"error\":\"invalid-exp-claim\"}".to_string(),
                    }
                }
                if let Some(nbf_val) = claims_obj.get("nbf") {
                    match nbf_val.as_f64() {
                        Some(nbf) if nbf.is_finite() => {
                            if now < nbf {
                                return "{\"ok\":false,\"error\":\"token-not-yet-valid\"}"
                                    .to_string();
                            }
                        }
                        _ => return "{\"ok\":false,\"error\":\"invalid-nbf-claim\"}".to_string(),
                    }
                }
                let payload_str =
                    serde_json::to_string(&data.claims).unwrap_or_else(|_| "{}".to_string());
                serde_json::json!({ "ok": true, "payload": payload_str }).to_string()
            }
            Err(_) => "{\"ok\":false,\"error\":\"invalid-signature\"}".to_string(),
        }
    }

    fn decode_pem_spki_der(public_key_pem: &str) -> Option<Vec<u8>> {
        if !public_key_pem.contains("-----BEGIN PUBLIC KEY-----")
            || !public_key_pem.contains("-----END PUBLIC KEY-----")
            || public_key_pem.contains("PRIVATE KEY")
        {
            return None;
        }
        let body: String = public_key_pem
            .lines()
            .filter(|line| !line.trim().starts_with("-----"))
            .map(|line| line.trim())
            .collect();
        if body.is_empty() {
            return None;
        }
        base64::engine::general_purpose::STANDARD.decode(&body).ok()
    }

    pub fn timing_safe_equal(left: impl AsRef<str>, right: impl AsRef<str>) -> bool {
        let a = left.as_ref().as_bytes();
        let b = right.as_ref().as_bytes();
        bool::from(a.ct_eq(b))
    }

    pub fn random_bytes_hex(byte_length: i64) -> String {
        use rand::RngCore;
        let count = byte_length.max(1) as usize;
        let mut buf = vec![0u8; count];
        rand::rngs::OsRng.fill_bytes(&mut buf);
        encode_hex(&buf)
    }

    pub fn hmac_sha256_hex(secret: impl AsRef<str>, payload: impl AsRef<str>) -> String {
        use hmac::Mac;
        let mut mac = hmac::Hmac::<sha2::Sha256>::new_from_slice(secret.as_ref().as_bytes()).expect("HMAC accepts any key size");
        mac.update(payload.as_ref().as_bytes());
        encode_hex(&mac.finalize().into_bytes())
    }

    pub async fn hmac_sha256_hex_async(secret: String, payload: String) -> String {
        hmac_sha256_hex(secret, payload)
    }

    pub fn default_password_algorithm() -> String {
        "scrypt-n32768-r8-p1".to_string()
    }

    pub fn hash_password_pbkdf2(password: impl AsRef<str>, salt_hex: impl AsRef<str>) -> String {
        use sha2::Sha256;
        let mut derived = [0u8; 32];
        pbkdf2::pbkdf2_hmac::<Sha256>(
            password.as_ref().as_bytes(),
            salt_hex.as_ref().as_bytes(),
            210_000,
            &mut derived,
        );
        encode_hex(&derived)
    }

    pub async fn hash_password_pbkdf2_async(password: String, salt_hex: String) -> String {
        hash_password_pbkdf2(password, salt_hex)
    }

    pub fn hash_password_scrypt(password: impl AsRef<str>, salt_hex: impl AsRef<str>) -> String {
        // OWASP-compliant N = 2^15 = 32768, r = 8, p = 1 (32 MiB work factor).
        let params = scrypt::Params::new(15, 8, 1, 32).expect("valid scrypt params");
        let mut derived = [0u8; 32];
        scrypt::scrypt(
            password.as_ref().as_bytes(),
            salt_hex.as_ref().as_bytes(),
            &params,
            &mut derived,
        )
        .expect("scrypt derivation failed");
        encode_hex(&derived)
    }

    pub fn hash_password_scrypt_legacy(
        password: impl AsRef<str>,
        salt_hex: impl AsRef<str>,
    ) -> String {
        // Legacy N = 2^14 = 16384 for verifying pre-upgrade stored password hashes.
        let params = scrypt::Params::new(14, 8, 1, 32).expect("valid scrypt params");
        let mut derived = [0u8; 32];
        scrypt::scrypt(
            password.as_ref().as_bytes(),
            salt_hex.as_ref().as_bytes(),
            &params,
            &mut derived,
        )
        .expect("scrypt derivation failed");
        encode_hex(&derived)
    }

    pub fn verify_jwt_hs256(
        token: impl AsRef<str>,
        secret: impl AsRef<str>,
        now_seconds: i64,
    ) -> String {
        let sec = secret.as_ref();
        if sec.is_empty() {
            return "{\"ok\":false,\"error\":\"empty-secret\"}".to_string();
        }
        let key = jsonwebtoken::DecodingKey::from_secret(sec.as_bytes());
        verify_jwt_with_key(token.as_ref(), &key, jsonwebtoken::Algorithm::HS256, now_seconds)
    }

    pub fn verify_jwt_rs256_pem(
        token: impl AsRef<str>,
        public_key_pem: impl AsRef<str>,
        now_seconds: i64,
    ) -> String {
        let pem = public_key_pem.as_ref();
        if !pem.contains("BEGIN") || pem.contains("PRIVATE KEY") {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}".to_string();
        }
        let key = match jsonwebtoken::DecodingKey::from_rsa_pem(pem.as_bytes()) {
            Ok(k) => k,
            Err(_) => return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}".to_string(),
        };
        verify_jwt_with_key(token.as_ref(), &key, jsonwebtoken::Algorithm::RS256, now_seconds)
    }

    pub fn verify_jwt_eddsa_pem(
        token: impl AsRef<str>,
        public_key_pem: impl AsRef<str>,
        now_seconds: i64,
    ) -> String {
        let pem = public_key_pem.as_ref();
        // Enforce strict Ed25519 SPKI OID (1.3.101.112), rejecting Ed448 and non-Ed25519 keys.
        const ED25519_SPKI_PREFIX: [u8; 12] = [
            0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
        ];
        match decode_pem_spki_der(pem) {
            Some(der) if der.len() == 44 && der.starts_with(&ED25519_SPKI_PREFIX) => {}
            _ => return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}".to_string(),
        }
        let key = match jsonwebtoken::DecodingKey::from_ed_pem(pem.as_bytes()) {
            Ok(k) => k,
            Err(_) => return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}".to_string(),
        };
        verify_jwt_with_key(token.as_ref(), &key, jsonwebtoken::Algorithm::EdDSA, now_seconds)
    }

    pub async fn verify_jwt_hs256_async(
        token: String,
        secret: String,
        now_seconds: i64,
    ) -> String {
        verify_jwt_hs256(token, secret, now_seconds)
    }

    pub async fn verify_jwt_rs256_pem_async(
        token: String,
        public_key_pem: String,
        now_seconds: i64,
    ) -> String {
        verify_jwt_rs256_pem(token, public_key_pem, now_seconds)
    }

    pub async fn verify_jwt_eddsa_pem_async(
        token: String,
        public_key_pem: String,
        now_seconds: i64,
    ) -> String {
        verify_jwt_eddsa_pem(token, public_key_pem, now_seconds)
    }

    pub fn sanitize_html(html: impl AsRef<str>) -> String {
        ammonia::Builder::default().url_relative(ammonia::UrlRelative::Deny).add_clean_content_tags(&["svg", "math", "template"]).clean(html.as_ref()).to_string()
    }
}
