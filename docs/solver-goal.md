# Solver goals and evaluation / 解题器目标与评测

## What we are building / 我们要做什么

A local STEM tutor for study and exam preparation. Students should be able to ask in ordinary language, follow an explanation at their level, and use the method on a new problem. The visible answer, not a serialized payload or a tool transcript, is the teaching artifact.

做一个本地运行的解题器，服务于学习和备考。学生可以用自己的话提问，也可以只要提示、让模型批改自己的解法，或要一份能在考场写下来的完整过程。最好的答案不只是把结果报对，而是让学生知道为什么这一步成立，下次怎么自己做。

## What a useful answer looks like / 好答案的标准

- **Correctness / 算得对。** Respect the problem's assumptions, signs, units, and boundary conditions. Check pivotal calculations when practical. If the result cannot be verified, say what remains uncertain.
- **Reasoning / 讲得通。** Explain why the method applies and justify the step a student is most likely to get stuck on. Numerical agreement supports a proof but does not replace it. Keep exact values when useful.
- **Teaching / 学得会。** Match the detail to the student's request. Prefer one clear solution over several unexplained methods; add a useful check or common mistake when it helps. Do not give away the full solution when the student asks only for a hint.

## How we evaluate / 怎么评测

1. **Grade the visible answer for substance.** Record correctness, completeness of derivation or proof, and teaching usefulness separately. An incomplete proof is still incomplete even when every number is correct.
2. **Separate format from substance.** For tutoring, natural language, equations, tables, and exact fractions are all valid. JSON can help automation or serve an explicitly requested interface. If parsing fails, mark the format issue and review the visible answer rather than labeling it mathematically wrong. An executable function remains a substantive requirement when the task explicitly asks for code.
3. **Keep benchmarks reproducible.** Preserve historical scores under their original rules. Report new answer-level judgments separately from frozen benchmark pass rates, and disclose what was checked by execution versus manual review.
4. **Keep the default path simple.** Tools can check calculations, but students should not have to satisfy a tool protocol to read the final explanation. Treat latency and token cost as tradeoffs, not substitutes for being correct and understandable.
