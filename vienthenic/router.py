"""Pure translation policy. Backend, hardware and UI are separate."""

from collections import Counter
import re
from .dictionary import normalize, TASKS
from .hybrid import hints


class InvalidOutput(ValueError):
    """Generation stopped without a usable answer."""


class Unavailable(RuntimeError):
    pass


def plan(src, dst, task, catalog, *, hybrid=True):
    if type(hybrid) is not bool:
        raise TypeError("hybrid phải là bool.")
    languages = {"en", "vi", *catalog}
    if not all(isinstance(v, str) and v in languages for v in (src, dst)) or src == dst:
        raise ValueError("Cần chọn hai ngôn ngữ khác nhau trong danh sách.")
    if task not in TASKS:
        raise ValueError("Nhiệm vụ không hợp lệ.")
    if "en" in (src, dst) and task != "sentence":
        raise ValueError("Tiếng Anh chỉ hỗ trợ dịch câu.")
    if task == "gloss" and dst != "vi":
        raise ValueError("Chỉ giải nghĩa về tiếng Việt.")
    route = [src, dst] if "vi" in (src, dst) else [src, "vi", dst]
    for lang in (src, dst):
        if (
            lang in catalog
            and not catalog[lang].get(task)
            and not (hybrid and task == "sentence")
        ):
            raise ValueError(f"Không có dữ liệu {task} cho {lang}. Hãy thử tra cứu.")
    return route


def issues(source, result):
    if not result:
        return ["Kết quả rỗng."]
    warnings = []
    words = result.casefold().split()
    if any(
        words[i : i + n] == words[i + n : i + 2 * n] == words[i + 2 * n : i + 3 * n]
        for n in range(1, 13)
        for i in range(len(words) - 3 * n + 1)
    ):
        warnings.append("Phát hiện chuỗi lặp liên tiếp.")
    if Counter(re.findall(r"\d+", source)) != Counter(re.findall(r"\d+", result)):
        warnings.append("Các chữ số thay đổi so với đầu vào.")
    if "\ufffd" in result:
        warnings.append("Có ký tự bị lỗi.")
    return warnings


def translate(request, catalog, backend):
    src, dst = request.get("src"), request.get("dst")
    task = request.get("task", "sentence")
    text = normalize(request.get("text"))
    if not text:
        raise ValueError("Hãy nhập nội dung cần dịch.")
    hybrid = request.get("hybrid", True)
    experimental = request.get("zero_shot", False)
    route = plan(src, dst, task, catalog, hybrid=hybrid)
    hybrid = hybrid and task == "sentence"
    if type(experimental) is not bool or (experimental and not hybrid):
        raise ValueError("zero_shot chỉ dùng cho chế độ dịch câu kết hợp.")
    override = request.get("pivot")
    pivot = None
    if override is not None:
        pivot = normalize(override)
        if len(route) != 3 or not pivot:
            raise ValueError("Câu trung gian không hợp lệ.")
    steps = []
    reply = dict(
        route=route,
        task=task,
        steps=steps,
        hints=[],
        candidate=None,
        output=None,
        warnings=[],
        status="review",
        pivot=pivot,
        edited=pivot is not None,
    )
    hops = list(zip(route, route[1:]))
    if pivot is not None:
        warnings = issues(text, pivot)
        if warnings:
            return dict(reply, warnings=warnings)
        hops = hops[1:]
        text = pivot
    for first, last in hops:
        gemma = "en" in (first, last)
        mode = task
        evidence = None
        if hybrid and not gemma:
            lang = last if first == "vi" else first
            missing = not catalog[lang]["sentence"]
            try:
                evidence = hints(text, first, last)
                reply["hints"].append(evidence)
            except FileNotFoundError as exc:
                if missing:
                    raise Unavailable(str(exc)) from exc
                reply["warnings"].append(str(exc))
            if missing:
                reply["warnings"].append(
                    f"{lang} chưa có câu train. Cần kiểm tra từ vựng và ngữ pháp."
                )
                if not experimental:
                    return fallback(reply, evidence)
                mode = "zero_shot"
        try:
            backend.check([(first, last)], mode)
        except Unavailable as exc:
            if evidence is None:
                raise
            reply["warnings"].append(str(exc))
            return fallback(reply, evidence)
        for attempt in range(1, 2 if gemma else 3):
            try:
                result = normalize(backend.generate(first, last, text, mode, attempt))
                warnings = issues(text, result)
            except Unavailable as exc:
                if evidence is None:
                    raise
                reply["warnings"].append(str(exc))
                return fallback(reply, evidence)
            except InvalidOutput as exc:
                result = ""
                warnings = [str(exc)]
            if not warnings:
                break
        steps.append(
            dict(
                src=first,
                dst=last,
                model="GemmaX2" if gemma else "ByT5-small",
                attempts=attempt,
                accepted=not warnings and mode != "zero_shot",
                mode=mode,
            )
        )
        if warnings:
            reply["warnings"].extend(warnings)
            return reply
        if mode == "zero_shot":
            reply["candidate"] = result
            return reply
        if last == "vi" and len(route) == 3:
            reply["pivot"] = result
        text = result
    return dict(reply, status="translated", output=text)


def fallback(reply, evidence):
    if evidence["matched"] or evidence["examples"]:
        reply["status"] = "suggestions"
    else:
        reply["warnings"].append(
            "Không có mục từ khớp. Hãy bổ sung hoặc sửa câu trung gian nếu có."
        )
    return reply
