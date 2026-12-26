"""spBLEU, chrF++ và COMET cho một hệ dịch."""

COMET_MODEL = "Unbabel/wmt22-comet-da"


def score(hypotheses, references, sources=None, comet=False, comet_model=COMET_MODEL,
          batch_size=16):
    """Trả về dict điểm và chữ ký sacreBLEU để người khác tái lập đúng cấu hình chấm."""
    from sacrebleu.metrics import BLEU, CHRF
    if len(hypotheses) != len(references):
        raise ValueError("Số câu dịch và số câu tham chiếu khác nhau.")
    bleu = BLEU(tokenize="flores200")   # spBLEU: BLEU trên token SentencePiece của FLORES-200
    chrf = CHRF(word_order=2)           # chrF++: n-gram ký tự cộng unigram, bigram từ
    result = {
        "spBLEU": round(bleu.corpus_score(hypotheses, [references]).score, 2),
        "chrF++": round(chrf.corpus_score(hypotheses, [references]).score, 2),
        "signatures": {"spBLEU": str(bleu.get_signature()), "chrF++": str(chrf.get_signature())},
    }
    if comet:
        if sources is None:
            raise ValueError("COMET cần câu nguồn.")
        import torch
        from comet import download_model, load_from_checkpoint
        model = load_from_checkpoint(download_model(comet_model))
        rows = [dict(src=s, mt=h, ref=r) for s, h, r in zip(sources, hypotheses, references)]
        output = model.predict(rows, batch_size=batch_size,
                               gpus=1 if torch.cuda.is_available() else 0)
        result["COMET"] = round(100 * output.system_score, 2)   # thang 0–100 như hai độ đo kia
        result["signatures"]["COMET"] = comet_model
    return result
