#!/usr/bin/env python3
"""
Test runner script for TraceTamer end-to-end tests.
This script provides a simple way to run the end-to-end tests for the TraceTamer application.
"""

import os
import sys
import argparse
import subprocess

def run_tests(options):
    """Run the end-to-end tests with the given options."""
    # Construct the pytest command with the specified options
    command = ["pytest"]
    
    # Add verbosity flags
    if options.verbose:
        command.append("-v")
    if options.very_verbose:
        command.append("-vv")
    
    # Add other flags
    if options.stop_on_error:
        command.append("-x")
    if options.show_output:
        command.append("-s")
    
    # Add specific test if provided
    if options.test:
        command.append(f"test_tracetamer.py::TestTraceTamer::{options.test}")
    else:
        command.append("test_tracetamer.py")
    
    # Run the command
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Tests failed with error code {e.returncode}")
        sys.exit(e.returncode)

def list_tests():
    """List all available tests in the test file."""
    print("Available TraceTamer tests:")
    try:
        with open("test_tracetamer.py", "r") as f:
            content = f.read()
        
        # Find all test methods in the file
        import re
        test_methods = re.findall(r'def (test_[a-zA-Z0-9_]+)\(', content)
        
        for i, test in enumerate(test_methods, 1):
            print(f"{i}. {test}")
        
        print("\nRun a specific test with: python run_tests.py --test <test_name>")
    except FileNotFoundError:
        print("Error: test_tracetamer.py not found in the current directory.")
        sys.exit(1)

def main():
    """Parse command line arguments and run tests."""
    parser = argparse.ArgumentParser(description="Run TraceTamer end-to-end tests")
    parser.add_argument("-v", "--verbose", action="store_true", 
                        help="Enable verbose output")
    parser.add_argument("-vv", "--very-verbose", action="store_true", 
                        help="Enable very verbose output")
    parser.add_argument("-x", "--stop-on-error", action="store_true", 
                        help="Stop on first error")
    parser.add_argument("-s", "--show-output", action="store_true", 
                        help="Show output from tests")
    parser.add_argument("--test", type=str, 
                        help="Run a specific test (use --list to see available tests)")
    parser.add_argument("--list", action="store_true", 
                        help="List all available tests")
    
    options = parser.parse_args()
    
    if options.list:
        list_tests()
    else:
        run_tests(options)

if __name__ == "__main__":
    main()