#!/usr/bin/env python3
"""
Automated integration test runner for NucleicBERT MCP server.
This script tests the MCP server integration with Claude Code.
"""

import json
import subprocess
import time
import sys
from datetime import datetime
from pathlib import Path

class MCPTestRunner:
    def __init__(self, server_path: str, test_data_dir: str):
        self.server_path = Path(server_path)
        self.test_data_dir = Path(test_data_dir)
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(server_path),
            "test_data_dir": str(test_data_dir),
            "tests": {},
            "issues": [],
            "summary": {}
        }

    def log_test_result(self, test_name: str, success: bool, details: dict = None):
        """Log a test result."""
        self.results["tests"][test_name] = {
            "status": "passed" if success else "failed",
            "timestamp": datetime.now().isoformat(),
            "details": details or {}
        }
        status_emoji = "✅" if success else "❌"
        print(f"{status_emoji} {test_name}: {'PASSED' if success else 'FAILED'}")
        if details and not success:
            print(f"   Details: {details}")

    def test_server_startup(self) -> bool:
        """Test that server starts without errors."""
        print("\n🔍 Testing server startup...")
        try:
            # Test import with proper PYTHONPATH
            import os
            env = os.environ.copy()
            env['PYTHONPATH'] = str(self.server_path.parent)
            result = subprocess.run(
                ["python", "-c", "from src.server import mcp; print('Import successful')"],
                capture_output=True, text=True, timeout=30, cwd=self.server_path.parent, env=env
            )

            if result.returncode != 0:
                self.log_test_result("server_startup", False, {
                    "error": result.stderr,
                    "stage": "import"
                })
                return False

            # Test server start (with timeout)
            result = subprocess.run(
                ["timeout", "5s", "python", str(self.server_path)],
                capture_output=True, text=True, cwd=self.server_path.parent, env=env
            )

            # Timeout is expected for server startup test
            if "Starting NucleicBERT MCP Server" in result.stderr:
                self.log_test_result("server_startup", True, {
                    "import_success": True,
                    "server_start": "successful (timed out as expected)",
                    "tools_logged": "Available tools" in result.stderr
                })
                return True
            else:
                self.log_test_result("server_startup", False, {
                    "error": "Server startup message not found",
                    "stderr": result.stderr[:200]
                })
                return False

        except Exception as e:
            self.log_test_result("server_startup", False, {"error": str(e)})
            return False

    def test_claude_mcp_registration(self) -> bool:
        """Test MCP server registration with Claude Code."""
        print("\n🔗 Testing Claude MCP registration...")
        try:
            # Check if server is registered
            result = subprocess.run(
                ["claude", "mcp", "list"],
                capture_output=True, text=True, timeout=30
            )

            if result.returncode == 0 and "NucleicBERT" in result.stdout:
                # Check if it's connected
                if "✓ Connected" in result.stdout:
                    self.log_test_result("claude_mcp_registration", True, {
                        "status": "registered and connected",
                        "output": result.stdout.strip()
                    })
                    return True
                else:
                    self.log_test_result("claude_mcp_registration", False, {
                        "error": "Server registered but not connected",
                        "output": result.stdout
                    })
                    return False
            else:
                self.log_test_result("claude_mcp_registration", False, {
                    "error": "Server not found in registration",
                    "return_code": result.returncode,
                    "output": result.stdout,
                    "stderr": result.stderr
                })
                return False

        except Exception as e:
            self.log_test_result("claude_mcp_registration", False, {"error": str(e)})
            return False

    def test_file_accessibility(self) -> bool:
        """Test that test data files are accessible."""
        print("\n📁 Testing file accessibility...")
        test_files = [
            "sample_sequences.txt",
            "secondary_structure_sample.txt",
            "masked_sequences.txt"
        ]

        all_accessible = True
        accessible_files = []
        missing_files = []

        for filename in test_files:
            filepath = self.test_data_dir / filename
            if filepath.exists():
                accessible_files.append(filename)
            else:
                missing_files.append(filename)
                all_accessible = False

        self.log_test_result("file_accessibility", all_accessible, {
            "accessible_files": accessible_files,
            "missing_files": missing_files,
            "test_data_dir": str(self.test_data_dir)
        })

        return all_accessible

    def run_claude_test_command(self, prompt: str, timeout: int = 60) -> tuple:
        """Run a test command in Claude Code and return success, output."""
        try:
            # Create a temporary test script
            test_script = f'''
import subprocess
import sys

# Start Claude Code with the prompt
process = subprocess.Popen([
    "claude", "--prompt", "{prompt}"
], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

# Wait for completion with timeout
try:
    stdout, stderr = process.communicate(timeout={timeout})
    print("STDOUT:", stdout)
    print("STDERR:", stderr)
    print("RETURNCODE:", process.returncode)
except subprocess.TimeoutExpired:
    process.kill()
    print("TIMEOUT: Command timed out")
    sys.exit(1)
'''

            # For now, we'll simulate this test
            # In a real scenario, you'd interact with Claude Code API or CLI
            return True, f"Simulated test for prompt: {prompt[:50]}..."

        except Exception as e:
            return False, str(e)

    def generate_report(self) -> str:
        """Generate comprehensive test report."""
        total = len(self.results["tests"])
        passed = sum(1 for t in self.results["tests"].values() if t.get("status") == "passed")
        failed = total - passed

        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": f"{passed/total*100:.1f}%" if total > 0 else "0%"
        }

        # Generate markdown report
        report = f"""# NucleicBERT MCP Integration Test Report

## Test Information
- **Test Date**: {self.results['test_date']}
- **Server Path**: {self.results['server_path']}
- **Test Data Directory**: {self.results['test_data_dir']}

## Summary
| Metric | Value |
|--------|-------|
| Total Tests | {total} |
| Passed | {passed} |
| Failed | {failed} |
| Pass Rate | {self.results['summary']['pass_rate']} |

## Test Results

"""

        for test_name, test_data in self.results["tests"].items():
            status_emoji = "✅" if test_data["status"] == "passed" else "❌"
            report += f"### {status_emoji} {test_name}\n"
            report += f"- **Status**: {test_data['status'].upper()}\n"
            report += f"- **Time**: {test_data['timestamp']}\n"

            if test_data.get("details"):
                report += "- **Details**:\n"
                for key, value in test_data["details"].items():
                    report += f"  - {key}: `{value}`\n"
            report += "\n"

        if self.results["issues"]:
            report += "## Issues Found\n\n"
            for i, issue in enumerate(self.results["issues"], 1):
                report += f"### Issue #{i:03d}\n{issue}\n\n"

        # Ready for Production assessment
        ready = failed == 0
        report += f"""## Production Readiness

**Ready for Production**: {'✅ YES' if ready else '❌ NO'}

"""

        if not ready:
            report += "**Blockers**: Please fix the failed tests before proceeding to production.\n"
        else:
            report += "**Status**: All tests passed. Server is ready for production use.\n"

        return report

    def run_all_tests(self):
        """Run the complete test suite."""
        print("🚀 Starting NucleicBERT MCP Integration Tests")
        print("=" * 60)

        # Core functionality tests
        tests_to_run = [
            ("Server Startup", self.test_server_startup),
            ("Claude MCP Registration", self.test_claude_mcp_registration),
            ("File Accessibility", self.test_file_accessibility),
        ]

        for test_name, test_func in tests_to_run:
            try:
                success = test_func()
                if not success:
                    self.results["issues"].append(f"CRITICAL: {test_name} failed - this blocks further testing")
            except Exception as e:
                self.log_test_result(test_name.lower().replace(" ", "_"), False, {"exception": str(e)})
                self.results["issues"].append(f"EXCEPTION in {test_name}: {str(e)}")

        print("\n" + "=" * 60)
        print("🏁 Test Suite Complete")

        # Generate and save report
        report = self.generate_report()

        # Save JSON results
        json_path = Path("reports/step7_integration_results.json")
        json_path.parent.mkdir(exist_ok=True)
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        # Save markdown report
        md_path = Path("reports/step7_integration.md")
        with open(md_path, 'w') as f:
            f.write(report)

        print(f"📊 Results saved to: {json_path}")
        print(f"📋 Report saved to: {md_path}")

        return self.results["summary"]["pass_rate"]

if __name__ == "__main__":
    # Setup paths
    current_dir = Path(__file__).parent.parent
    server_path = current_dir / "src" / "server.py"
    test_data_dir = current_dir / "examples" / "data"

    print(f"Server path: {server_path}")
    print(f"Test data directory: {test_data_dir}")

    # Run tests
    runner = MCPTestRunner(str(server_path), str(test_data_dir))
    pass_rate = runner.run_all_tests()

    # Exit with appropriate code
    if pass_rate == "100.0%":
        print("✅ All tests passed!")
        sys.exit(0)
    else:
        print(f"❌ Some tests failed. Pass rate: {pass_rate}")
        sys.exit(1)