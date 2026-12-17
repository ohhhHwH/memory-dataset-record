#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/go2/obstacles_avoid/obstacles_avoid_client.hpp>
#include <unitree/robot/go2/sport/sport_client.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#include <net/if.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
using unitree::robot::go2::SportClient;
using Ns = std::uint64_t;
constexpr Ns ms = 1'000'000;
std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void interrupt(int) { interrupted.store(true); }

Ns now_ns() {
  // On Linux steady_clock and Python time.monotonic_ns use CLOCK_MONOTONIC.
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

void watch_parent() {
  const auto parent = getppid();
  struct sigaction sa {};
  sa.sa_handler = interrupt;
  sigemptyset(&sa.sa_mask);
  for (int sig : {SIGHUP, SIGTERM, SIGINT, SIGQUIT, SIGPIPE}) {
    if (sigaction(sig, &sa, nullptr)) throw std::runtime_error("sigaction failed");
  }
  if (prctl(PR_SET_PDEATHSIG, SIGHUP) || getppid() != parent)
    throw std::runtime_error("parent unavailable");
}

template <typename T>
bool decimal(std::string_view text, T& value) {
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  return parsed.ec == std::errc{} && parsed.ptr == end;
}

bool socket_type(int fd, int expected) {
  int type = 0;
  socklen_t len = sizeof(type);
  return getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &len) == 0 && type == expected;
}

void check_sockets(const std::string& iface) {
  sockaddr_un address{};
  socklen_t len = sizeof(address);
  if (!socket_type(STDIN_FILENO, SOCK_SEQPACKET) ||
      getpeername(STDIN_FILENO, reinterpret_cast<sockaddr*>(&address), &len) ||
      address.sun_family != AF_UNIX)
    throw std::runtime_error("expected Unix SOCK_SEQPACKET on stdin");

  // Keep the inherited owner descriptor open through SDK shutdown.
  const char* token = std::getenv("GO2_OWNER_FD");
  int fd = -1;
  const std::string name = "robonix-go2-sport-owner-" + iface;
  len = sizeof(address);
  if (!token || !decimal(token, fd) || fd < 3 || !socket_type(fd, SOCK_DGRAM) ||
      getsockname(fd, reinterpret_cast<sockaddr*>(&address), &len) ||
      address.sun_family != AF_UNIX || address.sun_path[0] != '\0' ||
      len != offsetof(sockaddr_un, sun_path) + 1 + name.size() ||
      std::memcmp(address.sun_path + 1, name.data(), name.size()) != 0)
    throw std::runtime_error("invalid GO2 sport owner socket");
}

struct Motion {
  float x = 0, y = 0, yaw = 0;
  Ns duration = 0;
  bool tracking = false;
};

double number(const char* text) {
  char* end;
  errno = 0;
  const double value = std::strtod(text, &end);
  if (errno || end == text || *end || !std::isfinite(value))
    throw std::runtime_error("invalid number");
  return value;
}

Motion parse_motion(std::string_view action, const char* speed, const char* seconds) {
  if (action == "stop") return {};
  const double v = number(speed), t = number(seconds);
  if (action == "track") {
    // A zero budget leaves the goal deadline to Nav2. Every command still
    // has to renew the independent, monotonic 180 ms watchdog.
    if (v != 0 || t < 0 || (t > 0 && t < 1) || t * 1e9 >= std::numeric_limits<Ns>::max()-now_ns()) throw std::runtime_error("invalid tracking budget");
    return {0, 0, 0, static_cast<Ns>(std::llround(t * 1e9)), true};
  }
  const bool turn = action == "turn-left" || action == "turn-right";
  if (v <= 0 || v > (turn ? 0.25 : 0.12) || static_cast<float>(v) == 0 ||
      t < 0.2 || t > 1.5 || v * t > (turn ? 0.25 : 0.10) + 1e-9)
    throw std::runtime_error("speed or duration out of bounds");
  Motion m;
  m.duration = static_cast<Ns>(std::llround(t * 1e9));
  if (action == "forward") m.x = v;
  else if (action == "backward") m.x = -v;
  else if (action == "left") m.y = v;
  else if (action == "right") m.y = -v;
  else if (action == "turn-left") m.yaw = v;
  else if (action == "turn-right") m.yaw = -v;
  else throw std::runtime_error("unsupported action");
  return m;
}

bool stop(SportClient& client) noexcept {
  for (int i = 0; i < 3; ++i) {
    try {
      if (client.StopMove() == 0) return true;
    } catch (...) {
      // A failed RPC must not skip the remaining stop attempts.
    }
  }
  std::fprintf(stderr, "StopMove unconfirmed after 3 attempts\n");
  return false;
}

bool status(const char* message);

// Only the supervised Nav2 stream owns this setting. Keep all switch RPCs
// outside the velocity loop, including recovery after a lost Set response.
class Nav2Avoidance {
 public:
  Nav2Avoidance() {
    client_.SetTimeout(0.20f);
    client_.Init();
  }

  bool prepare() noexcept {
    try {
      bool enabled = true;
      if (!read("before", enabled) && !read("before", enabled)) return false;
      if (!enabled) return true;
      // A cancellation can arrive while SwitchGet is in progress.
      pollfd control{STDIN_FILENO, POLLIN, 0};
      if (interrupted || poll(&control, 1, 0) != 0) return false;
      restore_ = true;  // The server can apply the write even if the reply is lost.
      const auto code = client_.SwitchSet(false);
      std::fprintf(stderr, "GO2_AVOIDANCE disable code=%d\n", code);
      if (code != 0) return false;
      if (read("verify", enabled) && !enabled) return true;
      // Allow one propagation interval after an acknowledged change.
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      return !interrupted && read("verify", enabled) && !enabled;
    } catch (...) {
      std::fprintf(stderr, "GO2_AVOIDANCE preparation exception\n");
      return false;
    }
  }

  bool restore() noexcept {
    if (!restore_) return true;
    for (int attempt = 0; attempt < 2; ++attempt) {
      try {
        const auto code = client_.SwitchSet(true);
        std::fprintf(stderr, "GO2_AVOIDANCE restore code=%d\n", code);
        bool enabled = false;
        if (read("restored", enabled) && enabled) return true;
      } catch (...) {
        std::fprintf(stderr, "GO2_AVOIDANCE restore exception\n");
      }
      if (!attempt) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
  }

 private:
  bool read(const char* stage, bool& enabled) {
    const auto code = client_.SwitchGet(enabled);
    std::fprintf(stderr, "GO2_AVOIDANCE %s code=%d enabled=%s\n", stage, code,
                 code ? "unknown" : (enabled ? "true" : "false"));
    return code == 0;
  }

  unitree::robot::go2::ObstaclesAvoidClient client_;
  bool restore_ = false;
};

// A timestamp authorizes one Move only. Never repeat the most recent velocity.
const char* drive(SportClient& client, Motion m, Ns ready, unsigned& moves,
                  std::optional<Nav2Avoidance>& avoidance) {
  Ns last = 0, watchdog = ready + 2000 * ms, end = std::numeric_limits<Ns>::max();
  bool classic = false, nav_ready = false, moving = false;
  while (!interrupted) {
    const Ns now = now_ns(), deadline = std::min(watchdog, end);
    if (now >= deadline) return !m.tracking && end <= watchdog ? nullptr : "heartbeat timeout or tracking limit";
    pollfd control{STDIN_FILENO, POLLIN, 0};
    const int wait_ms = static_cast<int>(std::min<Ns>(10, (deadline - now + ms - 1) / ms));
    const int rc = poll(&control, 1, wait_ms);
    if (rc < 0) return "poll interrupted";
    if (!rc) continue;
    if (!(control.revents & POLLIN)) return "control socket closed";
    char packet[20];
    const auto n = recv(STDIN_FILENO, packet, sizeof(packet), MSG_DONTWAIT | MSG_TRUNC);
    if (n <= 0 || n > static_cast<ssize_t>(sizeof(packet))) return "invalid packet or EOF";
    const std::string_view data(packet, n);
    const Ns received = now_ns();
    if (received >= deadline) return !m.tracking && end <= watchdog ? nullptr : "heartbeat timeout or tracking limit";
    if (data == "STOP") return moves || m.tracking ? nullptr : "STOP before motion";
    if (control.revents & (POLLHUP | POLLERR | POLLNVAL)) return "control socket lost";
    if (data == "CLASSIC" && !classic && !moves && !interrupted) {
      if (client.ClassicWalk(true) != 0 || !status("CLASSIC_OK"))
        return "ClassicWalk failed";
      classic = true;
      ready = now_ns();
      watchdog = ready + (m.tracking ? 5000 : 2000) * ms;
      continue;
    }
    if (data == "NAV2" && avoidance && classic && !nav_ready && !interrupted) {
      if (!avoidance->prepare() || interrupted) {
        status("AVOID_FAILED");
        return "GO2_AVOIDANCE off not confirmed";
      }
      ready = now_ns();
      watchdog = ready + 5000 * ms;
      if (!status("AVOID_OFF")) return "failed to acknowledge Nav2 setup";
      nav_ready = true;
      continue;
    }
    Ns stamp = 0;
    if (m.tracking) {
      // One local SOCK_SEQPACKET datagram per new controller sample (=Qff).
      static_assert(sizeof(float) == 4);
      if (!nav_ready || n != 16) return "invalid tracking packet";
      std::memcpy(&stamp, packet, 8);
      std::memcpy(&m.x, packet + 8, 4);
      std::memcpy(&m.yaw, packet + 12, 4);
      if (!std::isfinite(m.x) || !std::isfinite(m.yaw) ||
          m.x < 0 || m.x > 0.25f || std::abs(m.yaw) > 0.40f)
        return "invalid tracking velocity";
    } else if (!decimal(data, stamp)) {
      return "invalid heartbeat";
    }
    if (stamp < ready || stamp <= last ||
        stamp > received || received - stamp > 100 * ms || stamp > watchdog)
      return "invalid or stale heartbeat";
    if (!last && m.duration) {
      if (m.duration > std::numeric_limits<Ns>::max() - received) return "tracking duration overflow";
      end = received + m.duration;
    }
    last = stamp;
    watchdog = stamp + 180 * ms;
    if (interrupted) break;
    if (m.tracking && m.x == 0 && m.yaw == 0) {
      if (moving && !stop(client)) return "tracking stop failed";
      moving = false;
      continue;
    }
    moving = true;
    ++moves;
    if (client.Move(m.x, m.y, m.yaw) != 0) return "Move failed";
  }
  return "signal received";
}

bool status(const char* message) {
  return std::puts(message) >= 0 && std::fflush(stdout) == 0;
}

int run(SportClient& client, Motion motion) {
  std::this_thread::sleep_for(std::chrono::seconds(1));
  if (!stop(client)) return 1;
  std::optional<Nav2Avoidance> avoidance;
  if (motion.tracking) {
    try {
      avoidance.emplace();
    } catch (...) {
      std::fprintf(stderr, "GO2_AVOIDANCE client initialization failed\n");
      status("AVOID_FAILED");
      status("STOPPED");  // Initial StopMove succeeded, no motion was armed.
      return 1;
    }
  }
  unsigned moves = 0;
  const Ns ready = now_ns();
  const char* problem = nullptr;
  if (interrupted || !status("READY")) problem = "startup interrupted";
  else if (motion.duration || motion.tracking) {
    try {
      problem = drive(client, motion, ready, moves, avoidance);
    } catch (...) {
      problem = "motion exception";
    }
  }
  // Stop before logging, regardless of how the control loop ended.
  const bool stopped = (!motion.duration && !motion.tracking) || stop(client);
  const bool restored = !avoidance || avoidance->restore();
  if (!restored) {
    std::fprintf(stderr, "GO2_AVOIDANCE restoration unconfirmed\n");
    status("AVOID_RESTORE_FAILED");
  }
  const bool reported = stopped && status("STOPPED");
  std::fprintf(stderr, "moves=%u\n", moves);
  if (problem) std::fprintf(stderr, "%s\n", problem);
  return (problem || interrupted || !reported || !restored) ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) throw std::runtime_error("usage: go2_sport_worker IFACE ACTION SPEED SECONDS");
    const std::string iface = argv[1];
    if (iface.empty() || iface.size() >= IFNAMSIZ)
      throw std::runtime_error("invalid interface");
    const Motion motion = parse_motion(argv[2], argv[3], argv[4]);
    check_sockets(iface);
    watch_parent();
    unitree::robot::ChannelFactory::Instance()->Init(0, iface);
    SportClient client;
    client.SetTimeout(0.20f);
    client.Init();
    return run(client, motion);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "SDK initialization failed\n");
  }
  return 1;
}
