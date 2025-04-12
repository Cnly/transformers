from . import fliputils as fu
import multiprocessing as mp
from typing import List, Set, Callable, Any, Optional

class BFAPreparationError(Exception):
    """Raised when BFA preparation fails."""
    pass

class BFAError(Exception):
    """Base exception for BFA-induced errors."""
    pass

class BFATimeoutError(BFAError):
    """Raised when BFA process times out."""
    pass

class BFACrashError(BFAError):
    """Raised when BFA process crashes."""
    def __init__(self, exit_code: int):
        self.exit_code = exit_code
        super().__init__(f"BFA process crashed with exit code {exit_code}")

class BFAManager:
    def __init__(self, so_pattern: str, timeout: float = 1.0, bypass_mp_when_no_flips=True) -> None:
        """Initialize BFAManager with a library pattern to manage.

        Args:
            so_pattern: Regex pattern to match the library path
            timeout: Default timeout in seconds for run_with_flips
            bypass_mp_when_no_flips: Whether to bypass multiprocessing when no flips are applied
        """
        self.libinfo = fu.LoadedLibInfo.new(so_pattern)
        self.timeout = timeout
        # Don't use multiprocessing when no flips are applied (better debugging
        # experience)
        self.bypass_mp_when_no_flips = bypass_mp_when_no_flips
        self.flips: Iterable[fu.BitFlip] = []

    def run_with_flips(self, fn: Callable[[], Any], flips: Optional[List[fu.BitFlip]] = None, timeout: Optional[float] = None) -> Any:
        """Run a function in a new process after applying bit flips.

        Args:
            fn: Function to run after applying flips
            flips: Optional list of bit flips to apply. If None, uses the stored flips.
            timeout: Maximum time in seconds to wait for the function to complete.
                    If None, uses the timeout set in __init__

        Returns:
            Whatever the function returns

        Raises:
            BFATimeoutError: If the function execution exceeds the timeout
            BFACrashError: If the child process crashes during execution
            BFAError: For other BFA-related errors
        """

        timeout = timeout if timeout is not None else self.timeout
        flips_to_apply = set(flips if flips is not None else self.flips)

        if not flips_to_apply and self.bypass_mp_when_no_flips:
            # If no flips are applied, run the function directly
            return fn()

        with mp.Manager() as manager:
            result_list = manager.list()

            def _run_in_subprocess(results):
                try:
                    self.libinfo.apply_flips(flips_to_apply)
                except Exception as e:
                    results.append(("prepare_error", e))
                    import sys
                    sys.exit(0)

                try:
                    result = fn()
                    results.append(("success", result))
                    sys.exit(0)
                except Exception as e:
                    results.append(("error", e))

            process = mp.Process(target=_run_in_subprocess, args=(result_list,), daemon=True)

            try:
                process.start()
                process.join(timeout)

                if process.exitcode is None:
                    process.kill()
                    raise BFATimeoutError(f"BFA process timed out after {timeout} seconds")
                if process.exitcode > 1:  # TODO: Why?
                    raise BFACrashError(process.exitcode)
                if not result_list:
                    raise BFAError("Process exited without returning a result")

                status, result = result_list[0]
                if status == "prepare_error":
                    raise BFAPreparationError(f"Error preparing BFA: {str(result)}") from result
                if status == "error":
                    raise BFAError(f"Error in subprocess: {str(result)}") from result

                return result

            finally:
                # Clean up the process
                if process.is_alive():
                    process.kill()
