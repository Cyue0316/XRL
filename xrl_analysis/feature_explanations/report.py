"""Feature-level evidence reports; auxiliary rankings never become causal labels."""
from __future__ import annotations

import html
from pathlib import Path

from xrl_analysis.chapter5.artifacts import seal
from xrl_analysis.feature_explanations.measure import question_mean
from xrl_analysis.feature_explanations.plan import load_plan
from xrl_analysis.feature_explanations.runner import load_result
from xrl_analysis.sae.data import digest, write_json


def _ranking(lens, feature, kind="jacobian_lens"):
    return next(row for row in lens[kind] if row["feature_id"] == feature)


def _overlap(base, current):
    result = {}
    for side in ("positive", "negative"):
        a, b = ({r["token_id"] for r in ranking[side]} for ranking in (base, current))
        result[side + "_topk_jaccard"] = len(a & b) / len(a | b)
    return result


def _validation(result, feature, control):
    if result is None:
        return None
    derivatives = [r for r in result["output_link"]["records"] if r["feature_id"] == feature]
    return {"self_patch_valid": result["self_patch_valid"],
            "self_patch_max_abs_delta_ce": result["self_patch_max_abs_delta_ce"],
            "derivative_checks_passed": sum(r["within_tolerance"] for r in derivatives),
            "derivative_checks_total": len(derivatives),
            "mean_projected_jacobian": question_mean(derivatives, "projected_jacobian"),
            "mean_finite_difference": question_mean(derivatives, "finite_difference"),
            "derivatives": derivatives,
            "interventions": [r for r in result["interventions"] if r["feature_id"] in {None, feature, control}],
            "scope": result["scope"]}


def summarize(root, output):
    plan = load_plan(root)
    output = Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError("explanation report must be a new directory")
    output = output.resolve()
    if Path(root).resolve().is_relative_to(output) or output.is_relative_to(Path(root).resolve() / "jobs"):
        raise ValueError("report must not enclose or modify job artifacts")
    for path in plan["inputs"]:
        if output.is_relative_to(path) or Path(path).is_relative_to(output):
            raise ValueError("report must be separate from frozen input artifacts")
    # Verify every job and numerical artifact before creating any report files.
    results = {job["id"]: load_result(root, plan, job) for job in plan["jobs"]}
    models = {job["state_key"]: results[job["id"]]["result"] for job in plan["jobs"] if job["kind"] == "model"}
    cards = {job["state_key"]: results[job["id"]]["result"] for job in plan["jobs"] if job["kind"] == "cards"}
    base_key = next(key for key in models if plan["assets"][key]["state"]["kind"] == "base")
    if len({r["lens"]["fit_rows_hash"] for r in models.values()}) != 1:
        raise ValueError("checkpoint lenses were not fitted on the same corpus")
    features = []
    for feature in plan["features"]:
        canonical = _ranking(models[base_key]["lens"], feature)
        control = next(c for c in plan["controls"] if c["target"] == feature)
        checkpoints = []
        for key, result in models.items():
            ranking = _ranking(result["lens"], feature)
            generation = result["generation"]
            if generation is not None:
                generation = {**generation, "conditions": [r for r in generation["conditions"]
                    if r["feature_id"] in {None, feature, control["control"]}]}
            checkpoints.append({"state": plan["assets"][key]["state"], "state_key": key,
                "ranking": ranking, "direct_unembedding_control": _ranking(result["lens"], feature, "direct_unembedding_control"),
                "base_overlap": _overlap(canonical, ranking),
                "validation": _validation(result["validation"], feature, control["control"]), "generation": generation})
        features.append({"feature_id": feature, "candidate_label": None, "label_status": "needs_human_hypothesis_and_behavior_validation",
            "canonical_base_ranking": canonical, "control": control,
            "trajectories": [t for t in plan["trajectories"] if t["feature_id"] == feature],
            "contexts": [{"state": plan["assets"][key]["state"], "state_key": key,
                          **next(c for c in result["cards"] if c["feature_id"] == feature)} for key, result in cards.items()],
            "checkpoints": checkpoints})
    report = seal({"schema_version": 1, "plan_id": plan["plan_id"], "source_plan_id": plan["source_plan_id"],
        "dictionary_id": plan["dictionary_id"], "bank_id": plan["bank_id"], "selection_id": plan["selection"]["selection_id"],
        "base_state_key": base_key, "fit_rows_hash": models[base_key]["lens"]["fit_rows_hash"],
        "job_result_ids": {key: result["result_id"] for key, result in results.items()},
        "anchors": plan["anchors"], "missing_anchors": plan["missing_anchors"], "features": features,
        "max_step_gap": plan["max_step_gap"], "segment": plan["segment"],
        "protocol": {"cards_split": "discovery", "lens_split": "fit", "validation": plan["config"]["validation"],
                     "cache_dtypes": {key: a["cache_dtype"] for key, a in plan["assets"].items()},
                     "lens": plan["config"]["lens"], "cards": plan["config"]["cards"],
                     "tokenizer_note": plan["config"]["tokenizer_note"], "dtype": plan["config"]["dtype"],
                     "validation_questions": len(plan["validation_rows"]),
                     "generation_audit": plan["generation"]["audit"] if plan["generation"] else None},
        "interpretation": "fixed shared dictionary coordinates; base keywords anchor the label, checkpoint readouts may drift; activation/CE/success changes do not identify a unique training mediator"}, "report_id")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", report)
    with (output / "index.html").open("x", encoding="utf-8") as stream:
        stream.write(render_html(report))
    write_json(output / "completion.json", seal({"plan_id": plan["plan_id"], "report_id": report["report_id"],
        "files": {name: digest(output / name) for name in ("report.json", "index.html")}}, "completion_id"))
    return report


def _text(value):
    # COSEC: all labels, decoded tokens and snippets are escaped as plain HTML text.
    return html.escape(str(value), quote=True)


def _number(value):
    return "未测量" if value is None else f"{value:.5g}"


def _tokens(ranking, side):
    return " ".join(f'<code title="token {_text(r["token_id"])}; score {_number(r["score"])}">{_text(r.get("text", r["token_id"]))}</code>'
                    for r in ranking[side])


def _state(state):
    return "base" if state["kind"] == "base" else f'{state["arm"]} · seed {state["seed"]} · step {state["trainer_step"]}'


def _plot(trajectories, metric, label, gap):
    values = [p[metric] for t in trajectories for p in t["points"] if p[metric] is not None]
    if not values:
        return "<p>没有该指标的观测。</p>"
    max_step = max(p["step"] for t in trajectories for p in t["points"])
    ymax = max(values) or 1.
    colors = ["#1565c0", "#bd4d00", "#007d69", "#a12488", "#755ba5", "#5e6500"]
    parts = [f'<svg viewBox="0 0 720 240" role="img" aria-label="{_text(label)}">',
             '<path d="M55 15V210H695" fill="none" stroke="#777"/>',
             f'<text x="4" y="22">{_number(ymax)}</text><text x="30" y="211">0</text>',
             f'<text x="55" y="235">step 0</text><text x="640" y="235">{max_step}</text>']
    legends = []
    for i, trajectory in enumerate(trajectories):
        color = colors[i % len(colors)]
        name = f'{trajectory["arm"]} / seed {trajectory["seed"]}'
        legends.append(f'<span style="color:{color}">{_text(name)}</span>')
        previous = None
        for point in trajectory["points"]:
            value = point[metric]
            if value is None:
                previous = None
                continue
            x, y = 55 + 640 * point["step"] / max(1, max_step), 210 - 190 * value / ymax
            if previous is not None and point["step"] - previous[2] <= gap:
                parts.append(f'<path d="M{previous[0]:.2f} {previous[1]:.2f}L{x:.2f} {y:.2f}" fill="none" stroke="{color}"/>')
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5" fill="{color}"><title>{_text(name)}; step {point["step"]}; {_number(value)}</title></circle>')
            previous = x, y, point["step"]
    return f'<h4>{_text(label)}</h4>' + "".join(parts) + '</svg><p class="legend">' + " · ".join(legends) + "</p>"


def _snippet(example):
    if example is None:
        return "<em>无同条件、不同题目的低激活对照</em>"
    return (f'<p class="muted">{_text(example["sample_id"])} / {_text(example["difficulty_initial"])} / '
            f'position {example["position"]} / bin {example["position_bin"]} / activation {_number(example["activation"])}</p>'
            f'<pre>{_text(example["prefix"])}<mark>{_text(example["token"])}</mark>{_text(example["suffix"])}</pre>')


def render_html(report):
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">',
        '<title>SAE feature explanations</title>',
        '<style>body{max-width:1160px;margin:32px auto;padding:0 24px;font:16px/1.6 system-ui;color:#19232c;background:#f6f8fa}'
        'article,section{padding:22px;margin:20px 0;background:white;border:1px solid #d9e0e5;border-radius:8px}'
        'h1,h2,h3,h4{line-height:1.3}code{background:#edf2f7;padding:3px 5px;white-space:pre-wrap;overflow-wrap:anywhere}'
        'table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #ddd;text-align:left;padding:8px}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere}svg{width:100%;max-width:720px}svg text{font:12px system-ui}'
        'summary{cursor:pointer;font-weight:600}.muted,.legend{font-size:13px;color:#576675}.warning{color:#943b08}'
        '.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media(max-width:700px){.pair{display:block}}'
        '</style><h1>SAE 特征解释与学习动态</h1>',
        '<p>先查看固定 base J-Lens 关键词和 discovery 上下文，再核对不同 checkpoint 的读出及 held-out 干预。'
        '关键词只用于提出语义假设，尚未自动命名特征。</p>',
        f'<p class="muted">dictionary {_text(report["dictionary_id"])}<br>report {_text(report["report_id"])}</p>',
        '<p><a href="report.json">完整机器可读证据与逐题结果</a></p>',
        f'<p>固定语料拟合 J-Lens：fit split，最多 {report["protocol"]["lens"]["max_sequences"]} 题。'
        f'固定文本验证：{_text(report["protocol"]["validation"]["split"])}，'
        f'{report["protocol"]["validation_questions"]} 题，每题预先固定一条 response。'
        f'上下文匹配：观察难度 × {_text(report["segment"])} × 相对位置区间。</p>',
        f'<p class="muted">解释计算精度：{_text(report["protocol"]["dtype"])}；激活缓存精度见 JSON。'
        '曲线与 restore-base 使用原有缓存，若缓存精度不同，应考虑量化误差。</p>',
        '<p class="warning">曲线描述观测到的激活；J-Lens 描述辅助词表读出；ΔCE 描述固定文本的敏感性。'
        '它们均不能单独证明某个推理功能或训练中介机制。未配置自由生成时不报告准确率。</p>']
    if report["missing_anchors"]:
        parts.append(f'<p class="warning">缺失 {len(report["missing_anchors"])} 个请求的 checkpoint，未用邻近 step 替代。详见 JSON。</p>')
    parts.append('<nav>' + " · ".join(f'<a href="#f{f["feature_id"]}">Feature {f["feature_id"]}</a>' for f in report["features"]) + '</nav>')
    for feature in report["features"]:
        fid = feature["feature_id"]
        parts += [f'<article id="f{fid}"><h2>Feature {fid}</h2><p>语义标签：待人工提出并验证。</p>',
                  '<h3>共享 base 语义参照</h3><p>正向：' + _tokens(feature["canonical_base_ranking"], "positive") + '</p>',
                  '<p>负向：' + _tokens(feature["canonical_base_ranking"], "negative") + '</p>',
                  '<h3>全 checkpoint 激活动态</h3>']
        for metric, label in (("amplitude", "原坐标幅度：mean activation × decoder norm"), ("firing_rate", "激活频率"),
                              ("conditional_mean_activation", "激活条件下的平均强度（零激活处留空）")):
            parts.append(_plot(feature["trajectories"], metric, label, report["max_step_gap"]))
        parts.append(f'<p class="muted">横轴为实际 trainer step；相邻观测间隔超过 {report["max_step_gap"]} 不连线，不插值补齐缺失 checkpoint。</p>')
        control = feature["control"]
        parts.append(f'<p>匹配控制特征：{_text(control["control"] if control["control"] is not None else control["missing_reason"])}。'
                     '按 base discovery 激活频率及 decoder 范数预先匹配，详细匹配数值见 JSON。</p>')
        for checkpoint in feature["checkpoints"]:
            parts += [f'<section><h3>{_text(_state(checkpoint["state"]))}</h3>',
                      '<p>checkpoint J-Lens 正向：' + _tokens(checkpoint["ranking"], "positive") + '</p>',
                      '<p>负向：' + _tokens(checkpoint["ranking"], "negative") + '</p>',
                      f'<p class="muted">与 base top-k 词表交并比：正向 {_number(checkpoint["base_overlap"]["positive_topk_jaccard"])} / '
                      f'负向 {_number(checkpoint["base_overlap"]["negative_topk_jaccard"])}。包含 Jacobian、最终归一化及输出头的共同变化；这是描述性读出差异。</p>',
                      '<details><summary>直接 unembedding 对照</summary><p>正向：' + _tokens(checkpoint["direct_unembedding_control"], "positive") + '</p><p>负向：' + _tokens(checkpoint["direct_unembedding_control"], "negative") + '</p></details>']
            validation = checkpoint["validation"]
            if validation is None:
                parts.append('<p>固定文本干预：未测量。</p>')
            else:
                parts.append(f'<h4>局部导数与固定文本干预</h4><p>no-op / scale=1 自检：{_text(validation["self_patch_valid"])}；'
                             f'有限差分符合容差：{validation["derivative_checks_passed"]}/{validation["derivative_checks_total"]}；'
                             f'平均投影导数 {_number(validation["mean_projected_jacobian"])}，有限差分 {_number(validation["mean_finite_difference"])}。</p>')
                if not validation["self_patch_valid"] or validation["derivative_checks_passed"] != validation["derivative_checks_total"]:
                    parts.append('<p class="warning">存在数值自检失败；请检查精度、差分剂量与模型实现，暂不据此作机制结论。</p>')
                parts.append('<table><tr><th>角色 / feature</th><th>条件</th><th>按题平均 ΔCE</th></tr>')
                for intervention in validation["interventions"]:
                    parts.append(f'<tr><td>{_text(intervention["role"])} / {_text(intervention["feature_id"])}</td>'
                                 f'<td>{_text(intervention["condition"])}</td><td>{_number(intervention["question_mean_delta_ce"])}</td></tr>')
                parts.append('</table><p class="muted">正 ΔCE 表示固定 response 变得更不可能；不等于答题准确率降低。restore-base 将所选特征系数恢复到同文本 base 缓存值，保留其他特征及重建残差。</p>')
            generation = checkpoint["generation"]
            if generation is None:
                parts.append('<p>自由生成：未测量。</p>')
            else:
                parts.append(f'<h4>配对自由生成</h4><p>相同采样种子；self-patch 自检 {_text(generation["self_patch_valid"])}。'
                             '以下是描述性数学 verifier 得分，无置信区间，未验证具体推理行为。</p>')
                if not generation["audit"]["training_overlap_checked"]:
                    parts.append('<p class="warning">未提供训练排除清单，尚未核查训练重叠。</p>')
                if not generation["self_patch_valid"]:
                    parts.append('<p class="warning">scale=1 与完整模型的采样不一致，暂不据此解释特征效果。</p>')
                parts.append('<table><tr><th>角色 / feature</th><th>scale</th><th>得分</th><th>配对 Δscore</th></tr>')
                for condition in generation["conditions"]:
                    parts.append(f'<tr><td>{_text(condition["role"])} / {_text(condition["feature_id"])}</td><td>{_text(condition["scale"])}</td>'
                                 f'<td>{_number(condition["mean_score"])}</td><td>{_number(condition["paired_delta_score"])}</td></tr>')
                parts.append('</table>')
            parts.append('</section>')
        parts.append('<h3>高低激活上下文</h3>')
        for context in feature["contexts"]:
            parts.append(f'<details><summary>{_text(_state(context["state"]))} · {context["positive_questions"]} 题出现正激活</summary>')
            if not context["examples"]:
                parts.append('<p>没有正激活例子。</p>')
            for pair in context["examples"]:
                parts.append('<div class="pair"><div><h4>高激活</h4>' + _snippet(pair["high"]) +
                             '</div><div><h4>匹配低激活</h4>' + _snippet(pair["low"]) + '</div></div>')
            parts.append('</details>')
        parts.append('</article>')
    return "\n".join(parts) + '</html>'
