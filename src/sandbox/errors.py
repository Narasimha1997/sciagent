class SandboxError(RuntimeError):
    pass


class SandboxStartupError(SandboxError):
    pass


class CleanupError(SandboxError):
    pass


class TransferError(SandboxError):
    pass
