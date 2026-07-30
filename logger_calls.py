import sys
from subprocess import CREATE_NEW_CONSOLE, PIPE, Popen


def Log_Console():
    global logger_console
    logger_console = Popen(
        [sys.executable, "logger.py"],
        stdin=PIPE,
        text=True,
        creationflags=CREATE_NEW_CONSOLE,
    )
    return logger_console


def logger_console_print(message: str) -> None:
    logger_console.stdin.write(str(message) + "\n")
    logger_console.stdin.flush()
