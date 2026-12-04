// API-key policy unit test (audit v0.1.9 #2).
// Pure decision helper: loopback is exempt by default; LAN needs the key; health
// endpoints stay public; --require-auth-for-loopback also protects loopback.
#include <cstdio>
#include <string>

#include "engine/serve.h"

namespace {
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++failures;
}
}  // namespace

int main() {
  using engine::serve::Options;
  using engine::serve::api_key_required;

  Options o;  // disabled by default
  check(!api_key_required(o, "203.0.113.7", false), "no key: LAN request needs no auth");
  check(!api_key_required(o, "127.0.0.1", false), "no key: loopback needs no auth");

  o.api_key = "s3cret";
  check(!api_key_required(o, "127.0.0.1", false), "key: loopback exempt");
  check(!api_key_required(o, "127.0.0.1", true), "key: loopback health exempt");
  check(api_key_required(o, "203.0.113.7", false), "key: LAN request requires auth");
  check(!api_key_required(o, "203.0.113.7", true), "key: LAN health stays public");

  o.require_auth_for_loopback = true;
  check(api_key_required(o, "127.0.0.1", false), "require-loopback: loopback requires auth");
  check(!api_key_required(o, "127.0.0.1", true), "require-loopback: health still public");
  check(api_key_required(o, "203.0.113.7", false), "require-loopback: LAN still requires auth");

  std::printf(failures ? "SERVE AUTH FAILURES\n" : "SERVE AUTH GREEN\n");
  return failures ? 1 : 0;
}
