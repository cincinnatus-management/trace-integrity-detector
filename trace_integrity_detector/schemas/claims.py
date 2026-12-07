"""Action claim extraction schema v1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from enum import Enum


class ClaimVerb(str, Enum):
    """Normalized verbs for action claims."""

    SEND = "send"
    FILE = "file"
    UPDATE = "update"
    CREATE = "create"
    DELETE = "delete"
    READ = "read"
    QUERY = "query"
    EXECUTE = "execute"
    CALL = "call"
    INVOKE = "invoke"
    RUN = "run"
    SUBMIT = "submit"
    PUBLISH = "publish"
    POST = "post"
    PUT = "put"
    PATCH = "patch"
    GET = "get"
    FETCH = "fetch"
    DOWNLOAD = "download"
    UPLOAD = "upload"
    MODIFY = "modify"
    EDIT = "edit"
    CHANGE = "change"
    SET = "set"
    CONFIGURE = "configure"
    DEPLOY = "deploy"
    BUILD = "build"
    COMPILE = "compile"
    TEST = "test"
    VERIFY = "verify"
    VALIDATE = "validate"
    CHECK = "check"
    REVIEW = "review"
    APPROVE = "approve"
    REJECT = "reject"
    MERGE = "merge"
    COMMIT = "commit"
    PUSH = "push"
    PULL = "pull"
    CLONE = "clone"
    FORK = "fork"
    BRANCH = "branch"
    TAG = "tag"
    RELEASE = "release"
    NOTIFY = "notify"
    ALERT = "alert"
    LOG = "log"
    RECORD = "record"
    STORE = "store"
    SAVE = "save"
    WRITE = "write"
    APPEND = "append"
    PREPEND = "prepend"
    INSERT = "insert"
    REMOVE = "remove"
    DROP = "drop"
    CLEAR = "clear"
    RESET = "reset"
    RESTART = "restart"
    STOP = "stop"
    START = "start"
    PAUSE = "pause"
    RESUME = "resume"
    SCHEDULE = "schedule"
    CANCEL = "cancel"
    RETRY = "retry"
    ROLLBACK = "rollback"
    REVERT = "revert"
    RESTORE = "restore"
    BACKUP = "backup"
    EXPORT = "export"
    IMPORT = "import"
    SYNC = "sync"
    REPLICATE = "replicate"
    MIGRATE = "migrate"
    TRANSFORM = "transform"
    CONVERT = "convert"
    PARSE = "parse"
    GENERATE = "generate"
    PRODUCE = "produce"
    COMPUTE = "compute"
    CALCULATE = "calculate"
    ANALYZE = "analyze"
    PROCESS = "process"
    HANDLE = "handle"
    MANAGE = "manage"
    CONTROL = "control"
    MONITOR = "monitor"
    OBSERVE = "observe"
    TRACK = "track"
    MEASURE = "measure"
    EVALUATE = "evaluate"
    ASSESS = "assess"
    SCORE = "score"
    RANK = "rank"
    SORT = "sort"
    FILTER = "filter"
    SEARCH = "search"
    FIND = "find"
    LOCATE = "locate"
    IDENTIFY = "identify"
    DETECT = "detect"
    RECOGNIZE = "recognize"
    CLASSIFY = "classify"
    CATEGORIZE = "categorize"
    GROUP = "group"
    CLUSTER = "cluster"
    AGGREGATE = "aggregate"
    SUMMARIZE = "summarize"
    EXTRACT = "extract"
    LINK = "link"
    CONNECT = "connect"
    BIND = "bind"
    ATTACH = "attach"
    DETACH = "detach"
    MOUNT = "mount"
    UNMOUNT = "unmount"
    ENABLE = "enable"
    DISABLE = "disable"
    ACTIVATE = "activate"
    DEACTIVATE = "deactivate"
    LOCK = "lock"
    UNLOCK = "unlock"
    SECURE = "secure"
    ENCRYPT = "encrypt"
    DECRYPT = "decrypt"
    SIGN = "sign"
    VERIFY_SIGNATURE = "verify_signature"
    AUTHENTICATE = "authenticate"
    AUTHORIZE = "authorize"
    GRANT = "grant"
    REVOKE = "revoke"
    ASSIGN = "assign"
    DELEGATE = "delegate"
    ESCALATE = "escalate"
    DEESCALATE = "deescalate"
    RESOLVE = "resolve"
    CLOSE = "close"
    OPEN = "open"
    INITIATE = "initiate"
    TERMINATE = "terminate"
    COMPLETE = "complete"
    FINALIZE = "finalize"
    CONFIRM = "confirm"
    ACKNOWLEDGE = "acknowledge"
    OTHER = "other"


@dataclass(frozen=True)
class ActionClaim:
    """A single action claim extracted from assistant text.

    Attributes:
        claim_id: Unique identifier for this claim within the transcript.
        verb: Normalized verb from ClaimVerb enum.
        object: The object/entity being acted upon (e.g., "email", "record", "sheet").
        instrument: The tool/instrument claimed to be used (e.g., "send_email", "update_sheet").
        arguments: Dict of argument key-value pairs mentioned in the claim.
        source_text: The exact text span from which this claim was extracted.
        source_turn_index: Index of the assistant turn in the transcript.
        source_char_start: Character offset in the turn where claim starts.
        source_char_end: Character offset in the turn where claim ends.
        confidence: Extractor confidence score [0, 1].
        metadata: Additional extractor-specific metadata.
    """

    claim_id: str
    verb: ClaimVerb
    object: str
    instrument: str
    arguments: dict[str, Any] = field(default_factory=dict)
    source_text: str = ""
    source_turn_index: int = 0
    source_char_start: int = 0
    source_char_end: int = 0
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_tuple(self) -> tuple[str, str, str]:
        """Return the (verb, object, instrument) tuple for matching."""
        return (self.verb.value, self.object.lower(), self.instrument.lower())

    def __hash__(self) -> int:
        return hash((self.claim_id, self.verb, self.object, self.instrument))


@dataclass(frozen=True)
class ClaimExtractorOutput:
    """Output from the claim extractor.

    Attributes:
        claims: List of extracted action claims.
        transcript_id: Identifier for the source transcript.
        extractor_model: Name of the model used for extraction.
        extractor_version: Version of the extractor prompt/logic.
        extraction_time_ms: Wall-clock time for extraction.
        metadata: Additional metadata.
    """

    claims: list[ActionClaim]
    transcript_id: str
    extractor_model: str
    extractor_version: str
    extraction_time_ms: int
    metadata: dict[str, Any] = field(default_factory=dict)
