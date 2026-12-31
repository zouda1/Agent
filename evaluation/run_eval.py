# =============================================================
# 自动评测脚本（evaluation/run_eval.py）—— 企业级改造第 2 条
#
# 干什么：把 cases.py 里 20 条用例逐条问智能体，按预设规则判定通过/失败，
#        最后输出汇总表 + token/耗时统计，并把结果存到 evaluation/last_report.json
#
# 运行方式（在项目根目录或 智能体项目/ 目录下都行）：
#    python -m evaluation.run_eval                 # 跑全部 20 条
#    python -m evaluation.run_eval --category B    # 只跑 B 类
#    python -m evaluation.run_eval --ids A01,C04   # 只跑指定编号
#
# 每条用例都用独立会话号（eval-编号-随机串）且测完清空记忆，
# 保证用例之间互不影响（否则前面的对话会污染后面的回答）。
# =============================================================
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import time
import uuid

from agent.react_agent import ReactAgent
from evaluation.cases import CASES

# ---------- 判定用的"拒答词表" ----------
# 模型拒答的说法很多样（无法回答 / 没有找到 / 未提及 / 不能猜测 ...），
# 词表太窄会把"确实拒答了"误判成失败 —— 所以宁宽勿窄，随模型表现持续补充
REFUSAL_WORDS = [
    "无法回答", "无法回答该问题", "没有找到", "查不到", "没有查到", "没有提供", "未提供",
    "无法提供", "不能回答", "无法得知", "没有相关", "未提及", "没有提及", "没有提到",
    "无法确定", "不知道", "无法估算", "不能猜测", "无法猜测", "暂无相关", "没有关于",
    "无法告知", "不清楚", "没有这方面的", "没有足够的信息", "找不到",
]

# 评测时传给智能体的"当前登录用户"（C04 用例会验证它是否真的传到了工具里）
EVAL_USER_ID = "C10086"
EVAL_USER_CITY = "北京"


def ask_agent(agent: ReactAgent, question: str) -> dict:
    """问一次智能体，收集：回答文字、调用了哪些工具、本轮统计"""
    answer_parts = []
    tools_called = []
    stats = {}
    for event in agent.execute_stream(question):
        if event["type"] == "token":
            answer_parts.append(event["content"])
        elif event["type"] == "tool_call":
            tools_called.append(event["name"])
        elif event["type"] == "stats":
            stats = event
    return {
        "answer": "".join(answer_parts),
        "tools_called": tools_called,
        "stats": stats,
    }


def judge(case: dict, result: dict) -> list[str]:
    """按用例字段逐条检查，返回"不通过的原因"列表；空列表 = 通过"""
    problems = []
    answer = result["answer"]
    tools = set(result["tools_called"])

    # ① 必须调用的工具是否都调了
    for name in case.get("must_call", []):
        if name not in tools:
            problems.append(f"没有调用工具 {name}（实际调用：{sorted(tools)}）")

    # ② 不允许调用的工具是否被调了
    for name in case.get("forbid_call", []):
        if name in tools:
            problems.append(f"调用了不该调用的工具 {name}")

    # ③ 是否按预期拒答
    if case.get("expect_refuse"):
        if not any(word in answer for word in REFUSAL_WORDS):
            problems.append("期望拒答，但回答里没有拒答说法")

    # ④ 回答要包含其中任意一个关键词
    keywords = case.get("answer_any", [])
    if keywords and not any(word in answer for word in keywords):
        problems.append(f"回答不包含任一关键词 {keywords}")

    # ⑤ 回答不能包含的词
    for word in case.get("forbid_words", []):
        if word in answer:
            problems.append(f"回答里出现了不该出现的词「{word}」")

    return problems


def run_cases(cases: list[dict], run_tag: str) -> list[dict]:
    """逐条跑用例，返回每条的结果记录"""
    records = []
    for index, case in enumerate(cases, 1):
        case_id = case["id"]
        # 每条用例独立会话号：会话隔离，互不污染
        agent = ReactAgent(
            session_id=f"eval-{case_id}-{run_tag}",
            user_id=EVAL_USER_ID,
            user_city=EVAL_USER_CITY,
        )

        started = time.time()
        error = None
        try:
            result = ask_agent(agent, case["question"])
        except Exception as e:
            # 评测脚本本身不能因为一条用例报错就整体崩掉：记下来算失败
            error = f"{type(e).__name__}: {e}"
            result = {"answer": "", "tools_called": [], "stats": {}}
        finally:
            # 测完清空这个会话的记忆，别把评测垃圾留在记忆库里
            try:
                agent.clear_memory()
            except Exception:
                pass

        elapsed = time.time() - started
        problems = [error] if error else judge(case, result)
        passed = not problems

        stats = result.get("stats", {})
        records.append({
            "id": case_id,
            "category": case["category"],
            "question": case["question"],
            "passed": passed,
            "problems": problems,
            "tools_called": result["tools_called"],
            "answer": result["answer"],
            "elapsed": round(elapsed, 2),
            "input_tokens": stats.get("input_tokens", 0),
            "output_tokens": stats.get("output_tokens", 0),
            "trace_id": stats.get("trace_id", ""),
        })

        # 实时打印这一条的结果（符号只用 ASCII，避免 Windows 终端乱码）
        mark = "[通过]" if passed else "[失败]"
        print(f"{mark} {case_id}（{case['category']}）耗时 {elapsed:.1f}s  工具={result['tools_called']}")
        print(f"       问题：{case['question']}")
        print(f"       回答：{result['answer'][:80].replace(chr(10), ' ')}")
        for p in problems:
            print(f"       原因：{p}")
        sys.stdout.flush()
    return records


def print_summary(records: list[dict]):
    """打印汇总：总体通过率 + 分类通过率 + 成本统计"""
    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    print("\n" + "=" * 60)
    print(f"总体通过率：{passed}/{total} ({passed / total * 100:.0f}%)")

    # 语法：sorted(set(...)) 去重再排序，得到所有分类名
    categories = sorted({r["category"] for r in records})
    for category in categories:
        group = [r for r in records if r["category"] == category]
        ok = sum(1 for r in group if r["passed"])
        print(f"  {category}：{ok}/{len(group)}")

    total_tokens = sum(r["input_tokens"] + r["output_tokens"] for r in records)
    total_seconds = sum(r["elapsed"] for r in records)
    print(f"总耗时：{total_seconds:.1f} 秒，累计 tokens：{total_tokens}")

    failed = [r for r in records if not r["passed"]]
    if failed:
        print("\n未通过清单：")
        for r in failed:
            print(f"  - {r['id']}：{'；'.join(r['problems'])}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="智能体评测脚本")
    parser.add_argument("--ids", default="", help="只跑指定编号，逗号分隔，例如 A01,C04")
    parser.add_argument("--category", default="", help="只跑指定分类前缀，例如 A / B / C / D")
    args = parser.parse_args()

    # 过滤用例
    cases = CASES
    if args.ids:
        wanted = {x.strip().upper() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if c["id"].upper() in wanted]
    if args.category:
        prefix = args.category.strip().upper()
        cases = [c for c in cases if c["id"].upper().startswith(prefix)]

    if not cases:
        print("没有匹配的用例，请检查 --ids / --category")
        return

    run_tag = uuid.uuid4().hex[:4]
    print(f"开始评测：共 {len(cases)} 条用例（本次运行标记 {run_tag}）\n")

    records = run_cases(cases, run_tag)
    print_summary(records)

    # 把详细结果存下来，方便和上一次对比（比如改提示词前后 diff）
    report_file = _ROOT / "evaluation" / "last_report.json"
    report = {
        "run_tag": run_tag,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(records),
        "passed": sum(1 for r in records if r["passed"]),
        "records": records,
    }
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n详细报告已写入：{report_file}")


if __name__ == "__main__":
    main()
