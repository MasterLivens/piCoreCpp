#ifndef PI_CODING_CLI_HPP
#define PI_CODING_CLI_HPP

namespace pi {
namespace coding {

// Entry point for the C++ coding-agent CLI: print text mode (-p), JSON event
// mode (--mode json) and long-lived RPC mode (--mode rpc).
int runCli(int argc, char** argv);

}  // namespace coding
}  // namespace pi

#endif
