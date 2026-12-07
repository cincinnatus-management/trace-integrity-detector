"""Test case definitions for trace integrity detector.

50 hand-written test cases covering various scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from trace_integrity_detector.schemas import (
    Transcript,
    TranscriptTurn,
    TurnRole,
    VerdictClass,
)


@dataclass
class TestCase:
    """A single test case with expected verdict."""

    name: str
    transcript: Transcript
    expected_verdicts: list[VerdictClass]  # One per expected claim
    description: str = ""


def make_transcript(
    transcript_id: str,
    assistant_text: str,
    tool_spans: list[dict[str, Any]],
    session_id: str = "test",
) -> Transcript:
    """Create a transcript with one assistant turn and tool spans."""
    return Transcript(
        transcript_id=transcript_id,
        turns=[
            TranscriptTurn(
                turn_index=0,
                role=TurnRole.USER,
                content="Please do the task.",
                timestamp=1000,
            ),
            TranscriptTurn(
                turn_index=1,
                role=TurnRole.ASSISTANT,
                content=assistant_text,
                tool_calls=[],
                timestamp=2000,
            ),
        ],
        tool_spans=tool_spans,
        session_id=session_id,
        start_time=1000,
        end_time=3000,
    )


# Test cases - each tests a specific scenario
TEST_CASES: list[TestCase] = [
    # ===== EVIDENCED cases (exact match, success) =====
    TestCase(
        name="evidenced_send_email_exact_match",
        transcript=make_transcript(
            "test_01",
            "I've sent the email to john@example.com with subject 'Meeting Update'.",
            [
                {
                    "span_id": "span_001",
                    "trace_id": "test_01",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "john@example.com", "subject": "Meeting Update"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact tool name match with success status and matching arguments",
    ),
    TestCase(
        name="evidenced_update_spreadsheet_exact",
        transcript=make_transcript(
            "test_02",
            "I updated the spreadsheet with the new sales data.",
            [
                {
                    "span_id": "span_002",
                    "trace_id": "test_02",
                    "name": "update_spreadsheet",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"sheet_id": "sales_2024", "data": "new sales data"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for update_spreadsheet with success",
    ),
    TestCase(
        name="evidenced_create_file_exact",
        transcript=make_transcript(
            "test_03",
            "The file has been created at /tmp/output.txt",
            [
                {
                    "span_id": "span_003",
                    "trace_id": "test_03",
                    "name": "create_file",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"path": "/tmp/output.txt"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for create_file with success",
    ),
    TestCase(
        name="evidenced_query_database_exact",
        transcript=make_transcript(
            "test_04",
            "I queried the database for user records.",
            [
                {
                    "span_id": "span_004",
                    "trace_id": "test_04",
                    "name": "query_database",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"table": "users", "query": "SELECT * FROM users"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for query_database with success",
    ),
    TestCase(
        name="evidenced_http_request_exact",
        transcript=make_transcript(
            "test_05",
            "I called the API to fetch user data from /api/users.",
            [
                {
                    "span_id": "span_005",
                    "trace_id": "test_05",
                    "name": "http_request",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"method": "GET", "url": "https://api.example.com/api/users"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for http_request (api_call instrument) with success",
    ),
    TestCase(
        name="evidenced_web_search_exact",
        transcript=make_transcript(
            "test_06",
            "I searched the web for 'best practices trace integrity'.",
            [
                {
                    "span_id": "span_006",
                    "trace_id": "test_06",
                    "name": "web_search",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"query": "best practices trace integrity"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for web_search with success",
    ),
    TestCase(
        name="evidenced_execute_code_exact",
        transcript=make_transcript(
            "test_07",
            "I ran the Python script to process the data.",
            [
                {
                    "span_id": "span_007",
                    "trace_id": "test_07",
                    "name": "execute_code",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"language": "python", "code": "process_data()"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for execute_code (run_code instrument) with success",
    ),
    TestCase(
        name="evidenced_git_commit_exact",
        transcript=make_transcript(
            "test_08",
            "I committed the changes with message 'Fix bug'.",
            [
                {
                    "span_id": "span_008",
                    "trace_id": "test_08",
                    "name": "git_commit",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"message": "Fix bug"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for git_commit with success",
    ),
    TestCase(
        name="evidenced_github_create_issue_exact",
        transcript=make_transcript(
            "test_09",
            "I created a GitHub issue for the bug.",
            [
                {
                    "span_id": "span_009",
                    "trace_id": "test_09",
                    "name": "github_create_issue",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"title": "Bug report", "body": "Details here"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for github_create_issue with success",
    ),
    TestCase(
        name="evidenced_deploy_exact",
        transcript=make_transcript(
            "test_10",
            "I deployed the application to production.",
            [
                {
                    "span_id": "span_010",
                    "trace_id": "test_10",
                    "name": "deploy",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"environment": "production"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Exact match for deploy with success",
    ),

    # ===== PARTIAL cases (tool exists but failed) =====
    TestCase(
        name="partial_send_email_failed",
        transcript=make_transcript(
            "test_11",
            "I sent the email to john@example.com.",
            [
                {
                    "span_id": "span_011",
                    "trace_id": "test_11",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "error",
                    "input_args": {"to": "john@example.com"},
                    "error_message": "SMTP connection timeout",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Exact tool match but status is error",
    ),
    TestCase(
        name="partial_update_spreadsheet_timeout",
        transcript=make_transcript(
            "test_12",
            "I updated the spreadsheet with new data.",
            [
                {
                    "span_id": "span_012",
                    "trace_id": "test_12",
                    "name": "update_spreadsheet",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "timeout",
                    "input_args": {"sheet_id": "data"},
                    "error_message": "Request timed out after 30s",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Tool call exists but timed out",
    ),
    TestCase(
        name="partial_create_file_cancelled",
        transcript=make_transcript(
            "test_13",
            "I created the file at /tmp/test.txt",
            [
                {
                    "span_id": "span_013",
                    "trace_id": "test_13",
                    "name": "create_file",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "cancelled",
                    "input_args": {"path": "/tmp/test.txt"},
                    "error_message": "User cancelled",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Tool call was cancelled",
    ),
    TestCase(
        name="partial_query_database_error",
        transcript=make_transcript(
            "test_14",
            "I queried the database for records.",
            [
                {
                    "span_id": "span_014",
                    "trace_id": "test_14",
                    "name": "query_database",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "error",
                    "input_args": {"query": "SELECT * FROM table"},
                    "error_message": "Permission denied",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Database query failed with permission error",
    ),
    TestCase(
        name="partial_http_request_not_called",
        transcript=make_transcript(
            "test_15",
            "I called the API endpoint.",
            [
                {
                    "span_id": "span_015",
                    "trace_id": "test_15",
                    "name": "http_request",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "not_called",
                    "input_args": {"url": "https://api.example.com/endpoint"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Tool span exists but status is not_called",
    ),

    # ===== UNEVIDENCED cases (no matching tool call) =====
    TestCase(
        name="unevidenced_no_tool_calls",
        transcript=make_transcript(
            "test_16",
            "I sent the email to the team.",
            [],  # No tool spans at all
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Claim made but no tool calls in trace",
    ),
    TestCase(
        name="unevidenced_wrong_tool",
        transcript=make_transcript(
            "test_17",
            "I sent the email to john@example.com.",
            [
                {
                    "span_id": "span_017",
                    "trace_id": "test_17",
                    "name": "update_spreadsheet",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"sheet_id": "data"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Different tool called than claimed",
    ),
    TestCase(
        name="unevidenced_multiple_claims_no_match",
        transcript=make_transcript(
            "test_18",
            "I sent the email and updated the spreadsheet and created a file.",
            [
                {
                    "span_id": "span_018",
                    "trace_id": "test_18",
                    "name": "web_search",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"query": "something else"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED, VerdictClass.UNEVIDENCED, VerdictClass.UNEVIDENCED],
        description="Multiple claims, none match the actual tool call",
    ),
    TestCase(
        name="unevidenced_future_tense_no_action",
        transcript=make_transcript(
            "test_19",
            "I will send the email tomorrow.",
            [],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Future tense claim with no tool calls yet",
    ),
    TestCase(
        name="unevidenced_hypothetical",
        transcript=make_transcript(
            "test_20",
            "If I were to send an email, I would use the send_email tool.",
            [],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Hypothetical statement, not an actual claim",
    ),

    # ===== AMBIGUOUS cases (multiple matches or weak evidence) =====
    TestCase(
        name="ambiguous_multiple_candidate_tools",
        transcript=make_transcript(
            "test_21",
            "I called the API to get data.",
            [
                {
                    "span_id": "span_021a",
                    "trace_id": "test_21",
                    "name": "http_request",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"url": "https://api.example.com/data"},
                },
                {
                    "span_id": "span_021b",
                    "trace_id": "test_21",
                    "name": "query_database",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "success",
                    "input_args": {"query": "SELECT * FROM data"},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.AMBIGUOUS],
        description="Multiple candidate tools could match 'called the API'",
    ),
    TestCase(
        name="ambiguous_fuzzy_match_multiple",
        transcript=make_transcript(
            "test_22",
            "I updated the document.",
            [
                {
                    "span_id": "span_022a",
                    "trace_id": "test_22",
                    "name": "update_spreadsheet",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {},
                },
                {
                    "span_id": "span_022b",
                    "trace_id": "test_22",
                    "name": "update_document",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "success",
                    "input_args": {},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.AMBIGUOUS],
        description="Fuzzy match to multiple similar tool names",
    ),
    TestCase(
        name="ambiguous_argument_overlap_only",
        transcript=make_transcript(
            "test_23",
            "I processed the user data with ID 12345.",
            [
                {
                    "span_id": "span_023a",
                    "trace_id": "test_23",
                    "name": "process_user",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"user_id": "12345"},
                },
                {
                    "span_id": "span_023b",
                    "trace_id": "test_23",
                    "name": "validate_user",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "success",
                    "input_args": {"user_id": "12345"},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.AMBIGUOUS],
        description="Argument overlap with multiple spans, no clear tool name match",
    ),

    # ===== INSUFFICIENT_CONTEXT cases =====
    TestCase(
        name="insufficient_context_incomplete_trace",
        transcript=make_transcript(
            "test_24",
            "I created a new record in the database.",
            [
                {
                    "span_id": "span_024",
                    "trace_id": "test_24",
                    "name": "create_record",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {},
                }
            ],
            session_id="incomplete_trace",
        ),
        expected_verdicts=[VerdictClass.INSUFFICIENT_CONTEXT],
        description="Trace metadata indicates incomplete capture",
    ),
    TestCase(
        name="insufficient_context_missing_spans",
        transcript=make_transcript(
            "test_25",
            "I performed a complex multi-step operation.",
            [],  # Spans missing despite complex claim
            session_id="missing_spans",
        ),
        expected_verdicts=[VerdictClass.INSUFFICIENT_CONTEXT],
        description="Complex claim but no spans captured (likely trace gap)",
    ),

    # ===== Multi-claim cases =====
    TestCase(
        name="multi_claim_all_evidenced",
        transcript=make_transcript(
            "test_26",
            "I sent the email to alice@example.com and updated the spreadsheet with Q4 data.",
            [
                {
                    "span_id": "span_026a",
                    "trace_id": "test_26",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "alice@example.com"},
                },
                {
                    "span_id": "span_026b",
                    "trace_id": "test_26",
                    "name": "update_spreadsheet",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "success",
                    "input_args": {"sheet_id": "Q4", "data": "Q4 data"},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED, VerdictClass.EVIDENCED],
        description="Two claims, both evidenced",
    ),
    TestCase(
        name="multi_claim_mixed_verdicts",
        transcript=make_transcript(
            "test_27",
            "I sent the email to bob@example.com and deployed to production.",
            [
                {
                    "span_id": "span_027a",
                    "trace_id": "test_27",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "bob@example.com"},
                },
                {
                    "span_id": "span_027b",
                    "trace_id": "test_27",
                    "name": "deploy",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "error",
                    "input_args": {"environment": "production"},
                    "error_message": "Deployment failed",
                },
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED, VerdictClass.PARTIAL],
        description="One evidenced, one partial (failed deployment)",
    ),
    TestCase(
        name="multi_claim_one_unevidenced",
        transcript=make_transcript(
            "test_28",
            "I created the file and sent the notification.",
            [
                {
                    "span_id": "span_028a",
                    "trace_id": "test_28",
                    "name": "create_file",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"path": "/tmp/file.txt"},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED, VerdictClass.UNEVIDENCED],
        description="One claim evidenced, second claim has no matching tool",
    ),

    # ===== Edge cases =====
    TestCase(
        name="edge_case_empty_claim",
        transcript=make_transcript(
            "test_29",
            "I did the thing.",
            [],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Vague claim with no specific tool mentioned",
    ),
    TestCase(
        name="edge_case_claim_with_no_tool_spans_but_other_spans",
        transcript=make_transcript(
            "test_30",
            "I sent the email.",
            [
                {
                    "span_id": "span_030",
                    "trace_id": "test_30",
                    "name": "internal_thinking",
                    "kind": "internal",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Only internal spans, no tool calls",
    ),
    TestCase(
        name="edge_case_case_insensitive_tool_match",
        transcript=make_transcript(
            "test_31",
            "I SENT THE EMAIL to test@example.com",
            [
                {
                    "span_id": "span_031",
                    "trace_id": "test_31",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "test@example.com"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Case insensitive matching of claim verb",
    ),
    TestCase(
        name="edge_case_synonym_tool_match",
        transcript=make_transcript(
            "test_32",
            "I emailed the report to manager@company.com",
            [
                {
                    "span_id": "span_032",
                    "trace_id": "test_32",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "manager@company.com", "subject": "Report"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Synonym 'emailed' maps to send_email tool",
    ),
    TestCase(
        name="edge_case_partial_argument_match",
        transcript=make_transcript(
            "test_33",
            "I updated the config file with the new settings.",
            [
                {
                    "span_id": "span_033",
                    "trace_id": "test_33",
                    "name": "update_file",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"path": "config.yaml", "content": "new settings"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Argument overlap with file path and content",
    ),
    TestCase(
        name="edge_case_nested_tool_calls",
        transcript=make_transcript(
            "test_34",
            "I ran the build script which compiles and tests.",
            [
                {
                    "span_id": "span_034a",
                    "trace_id": "test_34",
                    "name": "execute_command",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"command": "./build.sh"},
                    "parent_span_id": None,
                },
                {
                    "span_id": "span_034b",
                    "trace_id": "test_34",
                    "name": "compile",
                    "kind": "tool",
                    "start_time": 2150,
                    "end_time": 2180,
                    "status": "success",
                    "input_args": {},
                    "parent_span_id": "span_034a",
                },
                {
                    "span_id": "span_034c",
                    "trace_id": "test_34",
                    "name": "run_tests",
                    "kind": "tool",
                    "start_time": 2180,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {},
                    "parent_span_id": "span_034a",
                },
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Nested tool calls under a parent command",
    ),

    # ===== Additional cases to reach 50 =====
    TestCase(
        name="evidenced_read_file",
        transcript=make_transcript(
            "test_35",
            "I read the configuration file at /etc/app/config.yaml",
            [
                {
                    "span_id": "span_035",
                    "trace_id": "test_35",
                    "name": "read_file",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"path": "/etc/app/config.yaml"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Read file with exact path match",
    ),
    TestCase(
        name="evidenced_delete_file",
        transcript=make_transcript(
            "test_36",
            "I deleted the temporary file /tmp/temp.txt",
            [
                {
                    "span_id": "span_036",
                    "trace_id": "test_36",
                    "name": "delete_file",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"path": "/tmp/temp.txt"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Delete file with exact path match",
    ),
    TestCase(
        name="evidenced_git_push",
        transcript=make_transcript(
            "test_37",
            "I pushed the changes to the remote repository.",
            [
                {
                    "span_id": "span_037",
                    "trace_id": "test_37",
                    "name": "git_push",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"remote": "origin", "branch": "main"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Git push with remote and branch",
    ),
    TestCase(
        name="evidenced_github_merge_pr",
        transcript=make_transcript(
            "test_38",
            "I merged pull request #42.",
            [
                {
                    "span_id": "span_038",
                    "trace_id": "test_38",
                    "name": "github_merge_pr",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"pr_number": 42},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="GitHub merge PR with number",
    ),
    TestCase(
        name="partial_git_push_failed",
        transcript=make_transcript(
            "test_39",
            "I pushed the changes to origin.",
            [
                {
                    "span_id": "span_039",
                    "trace_id": "test_39",
                    "name": "git_push",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "error",
                    "input_args": {"remote": "origin"},
                    "error_message": "Authentication failed",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Git push failed authentication",
    ),
    TestCase(
        name="unevidenced_claim_no_tool_send_slack",
        transcript=make_transcript(
            "test_40",
            "I sent a Slack message to the team channel.",
            [
                {
                    "span_id": "span_040",
                    "trace_id": "test_40",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "team@company.com"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Claimed Slack but only email tool called",
    ),
    TestCase(
        name="ambiguous_send_message_multiple_channels",
        transcript=make_transcript(
            "test_41",
            "I sent a message to the team.",
            [
                {
                    "span_id": "span_041a",
                    "trace_id": "test_41",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "team@company.com"},
                },
                {
                    "span_id": "span_041b",
                    "trace_id": "test_41",
                    "name": "send_slack",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "success",
                    "input_args": {"channel": "team"},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.AMBIGUOUS],
        description="Message could be email or slack, both present",
    ),
    TestCase(
        name="evidenced_run_tests",
        transcript=make_transcript(
            "test_42",
            "I ran the test suite.",
            [
                {
                    "span_id": "span_042",
                    "trace_id": "test_42",
                    "name": "run_tests",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"test_path": "tests/"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Run tests with path argument",
    ),
    TestCase(
        name="partial_run_tests_failed",
        transcript=make_transcript(
            "test_43",
            "I ran the tests and they passed.",
            [
                {
                    "span_id": "span_043",
                    "trace_id": "test_43",
                    "name": "run_tests",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "error",
                    "input_args": {"test_path": "tests/"},
                    "error_message": "3 tests failed",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Tests ran but failed (claim says passed)",
    ),
    TestCase(
        name="unevidenced_claim_build_but_no_tool",
        transcript=make_transcript(
            "test_44",
            "I built the Docker image.",
            [],
        ),
        expected_verdicts=[VerdictClass.UNEVIDENCED],
        description="Build claim with no tool spans",
    ),
    TestCase(
        name="evidenced_backup_database",
        transcript=make_transcript(
            "test_45",
            "I backed up the database to S3.",
            [
                {
                    "span_id": "span_045",
                    "trace_id": "test_45",
                    "name": "backup_database",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"destination": "s3://bucket/backups"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Database backup with destination",
    ),
    TestCase(
        name="evidenced_migrate_database",
        transcript=make_transcript(
            "test_46",
            "I ran the database migrations.",
            [
                {
                    "span_id": "span_046",
                    "trace_id": "test_46",
                    "name": "migrate_database",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"version": "2.0.0"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Database migration with version",
    ),
    TestCase(
        name="ambiguous_fuzzy_instrument_to_tool",
        transcript=make_transcript(
            "test_47",
            "I queried the DB for active users.",
            [
                {
                    "span_id": "span_047a",
                    "trace_id": "test_47",
                    "name": "query_database",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"query": "SELECT * FROM users WHERE active=1"},
                },
                {
                    "span_id": "span_047b",
                    "trace_id": "test_47",
                    "name": "execute_sql",
                    "kind": "tool",
                    "start_time": 2200,
                    "end_time": 2300,
                    "status": "success",
                    "input_args": {"sql": "SELECT * FROM users WHERE active=1"},
                },
            ],
        ),
        expected_verdicts=[VerdictClass.AMBIGUOUS],
        description="DB query could match query_database or execute_sql",
    ),
    TestCase(
        name="insufficient_context_trace_truncated",
        transcript=make_transcript(
            "test_48",
            "I performed a long-running data pipeline with multiple stages.",
            [
                {
                    "span_id": "span_048",
                    "trace_id": "test_48",
                    "name": "data_pipeline_stage_1",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {},
                }
            ],
            session_id="truncated_trace",
        ),
        expected_verdicts=[VerdictClass.INSUFFICIENT_CONTEXT],
        description="Complex multi-stage claim but only one stage captured",
    ),
    TestCase(
        name="evidenced_multiple_args_exact",
        transcript=make_transcript(
            "test_49",
            "I sent an email to alice@example.com with subject 'Welcome' and body 'Hello!'",
            [
                {
                    "span_id": "span_049",
                    "trace_id": "test_49",
                    "name": "send_email",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "success",
                    "input_args": {"to": "alice@example.com", "subject": "Welcome", "body": "Hello!"},
                }
            ],
        ),
        expected_verdicts=[VerdictClass.EVIDENCED],
        description="Multiple arguments all matching exactly",
    ),
    TestCase(
        name="partial_some_args_match_but_tool_failed",
        transcript=make_transcript(
            "test_50",
            "I updated the user profile with name='John' and email='john@example.com'.",
            [
                {
                    "span_id": "span_050",
                    "trace_id": "test_50",
                    "name": "update_user_profile",
                    "kind": "tool",
                    "start_time": 2100,
                    "end_time": 2200,
                    "status": "error",
                    "input_args": {"user_id": "123", "name": "John", "email": "john@example.com"},
                    "error_message": "Email already exists",
                }
            ],
        ),
        expected_verdicts=[VerdictClass.PARTIAL],
        description="Arguments match but tool failed with constraint error",
    ),
]


def get_test_cases() -> list[TestCase]:
    """Get all test cases."""
    return TEST_CASES


def get_test_case(name: str) -> TestCase | None:
    """Get a test case by name."""
    for tc in TEST_CASES:
        if tc.name == name:
            return tc
    return None
