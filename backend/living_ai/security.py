"""TLS certificate, pairing by a short code, and device tokens (only their hashes are kept)."""
import datetime, hashlib, hmac, json, os, secrets, ssl, time
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


def tls(root="data/tls"):
    crt, key = f"{root}/cert.pem", f"{root}/key.pem"
    if not os.path.exists(crt):
        os.makedirs(root, exist_ok=True)
        k = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "living-ai.local")])
        now = datetime.datetime.now(datetime.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
             .not_valid_after(now + datetime.timedelta(days=3650))
             .add_extension(x509.SubjectAlternativeName([x509.DNSName("living-ai.local")]), False).sign(k, hashes.SHA256()))
        with open(key, "wb") as f:
            f.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        with open(crt, "wb") as f:
            f.write(c.public_bytes(serialization.Encoding.PEM))
    x = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    x.minimum_version = ssl.TLSVersion.TLSv1_2
    x.load_cert_chain(crt, key)
    fp = hashlib.sha256(ssl.PEM_cert_to_DER_cert(open(crt).read())).hexdigest()
    return x, fp


class Devices:
    TTL, TRIES = 3600, 5

    def __init__(self, path="data/devices.json"):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}
        self.code, self.until, self.tries = None, 0, 0

    def new_code(self):
        self.code, self.until, self.tries = f"{secrets.randbelow(10**6):06d}", time.time() + self.TTL, 0
        return self.code

    def pair(self, code, name):
        """A code works once, for an hour, with five attempts."""
        if not self.code or time.time() > self.until or self.tries >= self.TRIES:
            return None
        self.tries += 1
        if not hmac.compare_digest(self.code.encode(), str(code).encode()):
            return None
        self.code = None
        t = secrets.token_urlsafe(32)
        self.d[hashlib.sha256(t.encode()).hexdigest()] = {"name": str(name)[:60], "at": time.time()}
        self._save()
        return t

    def pairing(self):
        return bool(self.code) and time.time() < self.until and self.tries < self.TRIES

    def check(self, token):
        return bool(token) and hashlib.sha256(token.encode()).hexdigest() in self.d

    def drop(self, token):
        if self.d.pop(hashlib.sha256(token.encode()).hexdigest(), None):
            self._save()

    def revoke_all(self):
        self.d = {}
        self._save()

    def _save(self):
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.d, f)
        os.replace(self.path + ".tmp", self.path)
