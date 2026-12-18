#ifndef PI_CODING_TOOLS_HPP
#define PI_CODING_TOOLS_HPP

#include <string>
#include <vector>

#include <pi/agent/types.hpp>

namespace pi {
namespace coding {

// Built-in tools bound to a working directory: read, write, edit, bash, grep,
// find, ls. Mirrors the coding-agent tool schemas and result text.
std::vector<agent::AgentTool> createBuiltinTools(const std::string& cwd);

agent::AgentTool createReadTool(const std::string& cwd);
agent::AgentTool createWriteTool(const std::string& cwd);
agent::AgentTool createEditTool(const std::string& cwd);
agent::AgentTool createBashTool(const std::string& cwd);
agent::AgentTool createGrepTool(const std::string& cwd);
agent::AgentTool createFindTool(const std::string& cwd);
agent::AgentTool createLsTool(const std::string& cwd);

// Shared helpers used by the bash RPC command too.
struct BashRunResult {
    std::string output;
    bool hasExitCode;
    int exitCode;
    bool cancelled;
    bool timedOut;
    bool truncated;
    double wallTimeSeconds;

    BashRunResult();
};

BashRunResult runShellCommand(const std::string& command,
                              const std::string& cwd,
                              bool hasTimeout,
                              double timeoutSeconds,
                              ai::AbortSignalPtr signal,
                              const std::function<void(const std::string&)>& onOutput);

}  // namespace coding
}  // namespace pi

#endif
