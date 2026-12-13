"""
Launch the elevator camera scripts side by side, one process each.

Each script owns one camera and its own YOLO instance; running them as
separate processes keeps a crash or a stalled stream in one from taking
the others down.
"""

import os
import subprocess
import sys
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

COMMANDS = {
    "Right elevator": "elev_demo_real_time_hikvision_Rx.py",
    "Left elevator": "elev_demo_real_time_hikvision_Lx.py",
}

STATUS_FILE = "Script_statuses.txt"
_status_lock = threading.Lock()


def log_status(command_name, status):
    # Append under a lock: several threads report here, and opening the
    # file in "w" mode made each write erase the others.
    with _status_lock:
        with open(STATUS_FILE, "a", encoding="utf-8") as log_file:
            log_file.write(f"{command_name}={status}\n")


def run_command(script, command_name):
    path = os.path.join(SCRIPT_DIR, script)

    if not os.path.exists(path):
        log_status(command_name, f"Missing: {script}")
        print(f"[{command_name}] script not found: {script}")
        return

    log_status(command_name, "Running")
    print(f"[{command_name}] starting {script}")

    # Output is not captured, so each script's log appears live instead of
    # only after it exits (these scripts run until stopped).
    result = subprocess.run([sys.executable, path])

    status = "Finished" if result.returncode == 0 else \
        f"Error: exit code {result.returncode}"
    log_status(command_name, status)
    print(f"[{command_name}] {status}")


def start_threads(commands=COMMANDS):
    threads = [
        threading.Thread(target=run_command, args=(script, name))
        for name, script in commands.items()
    ]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    print("All scripts have finished executing.")


if __name__ == "__main__":
    start_threads()
