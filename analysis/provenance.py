"""Optional offline inspection. No raw assertions or signer identity are persisted."""

from django.conf import settings


def inspect_credentials(upload, mime):
    if not settings.VERITAS_C2PA:
        return "Signature not verified"
    try:
        import c2pa

        upload.seek(0)
        cfg = c2pa.Settings.from_dict(
            {
                "verify": {
                    "remote_manifest_fetch": False,
                    "ocsp_fetch": False,
                    "verify_after_reading": True,
                    "verify_trust": True,
                }
            }
        )
        with c2pa.Context(cfg) as ctx:
            reader = c2pa.Reader.try_create(mime, upload, context=ctx)
            if reader is None:
                return "No embedded credentials found"
            with reader:
                state = reader.get_validation_state()
                if state != "Trusted":
                    return {
                        "Invalid": "Invalid credentials",
                        "Valid": "Valid but untrusted credentials",
                    }.get(state, "Unverified credentials")
                actions = []
                for assertion in reader.get_active_manifest().get("assertions", []):
                    if assertion.get("label") in ("c2pa.actions", "c2pa.actions.v2"):
                        actions.extend(assertion["data"]["actions"])
                return classify(actions)
    except Exception:
        return "Verification unavailable"
    finally:
        upload.seek(0)


def classify(actions):
    prefix = "http://cv.iptc.org/newscodes/digitalsourcetype/"
    claims = {(a.get("action"), a.get("digitalSourceType")) for a in actions}
    if any(src == prefix + "compositeWithTrainedAlgorithmicMedia" for _, src in claims):
        return "Trusted AI editing assertion"
    if ("c2pa.created", prefix + "trainedAlgorithmicMedia") in claims:
        return "Trusted generation assertion"
    if len(actions) == 1 and ("c2pa.created", prefix + "digitalCapture") in claims:
        return "Trusted capture assertion"
    return "Trusted manifest without a supported origin claim"
