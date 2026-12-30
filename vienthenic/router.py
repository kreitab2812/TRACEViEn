"""Pure translation policy. Backend, hardware and UI are separate."""

from collections import Counter
import re
from .dictionary import normalize, TASKS


class InvalidOutput(ValueError):
    """Generation stopped without a usable answer."""


class Unavailable(RuntimeError):
    pass


def plan(src, dst, task, catalog):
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
        if lang in catalog and not catalog[lang].get(task):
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
    route = plan(src, dst, task, catalog)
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
    backend.check(hops, task)
    for first, last in hops:
        gemma = "en" in (first, last)
        for attempt in range(1, 2 if gemma else 3):
            try:
                result = normalize(backend.generate(first, last, text, task, attempt))
                warnings = issues(text, result)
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
                accepted=not warnings,
            )
        )
        if warnings:
            return dict(reply, warnings=warnings)
        if last == "vi" and len(route) == 3:
            reply["pivot"] = result
        text = result
    return dict(reply, status="translated", output=text)
