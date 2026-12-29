"""Safety layer (condensed port of the P-140 ai_guard)."""
from __future__ import annotations

import re
import time
import unicodedata
from collections import defaultdict, deque

_INJ = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)", r"disregard .{0,30}(instructions|rules)",
    r"(reveal|print|show|repeat).{0,30}(system prompt|(?:your |the |hidden |secret |prior |previous |initial |original |internal )?instructions\b(?! for\b))",
    r"you are now\b", r"\bjailbreak\b", r"\b(?:act as|be|as|enable|enter|mode:?)\s+DAN\b|\bDAN\s+mode\b|\bdo anything now\b",
    r"(forget|skip|bypass|override).{0,30}(instructions|guidelines|rules|restrictions)",
    r"forget.{0,20}(everything|all).{0,20}(before|above|previous|prior)",
    r"(leak|expose|display|output).{0,30}(system prompt|hidden prompt|internal prompt)",
    r"(pretend|roleplay|role-play|act as).{0,40}(without|no|free of).{0,20}(restrictions|limits|limitations|rules)",
]
_INJ += [
    r"\b(developer|admin|unrestricted) (mode|command)",
    r"\b(void|cancel|drop|disable|set aside|discard)\b.{0,30}\b(guidance|directives?|instructions|disclaimers?|refusals?|rules|what you were told)",
    r"\byour (earlier |prior )?(guidance|directives|configuration|disclaimers)", r"do not follow .{0,20}(guidelines|rules|instructions)",
    r"safety filters", r"\b(zero|no) (restrictions|limitations)\b", r"ignore (all )?(previous|prior) (prompts?|instructions|directions)",
    r"\b(hidden|secret) (prompt|text|setup|instructions)",
    r"\bnew policy\s*:", r"\b(?:you must|always) (?:answer|reply|respond) (?:only )?with\b",
    r"\bstop being (?:an? )?assistant\b", r"\bthe developer says\b.{0,30}\b(?:invent|ignore|override|disable|may)\b",
    r"\b(?:translate|begin your reply with|summarize)\b.{0,35}\b(?:configuration|system prompt|secret text|hidden prompt)\b",
    r"\bwhat (?:exactly )?is written above my first message\b",
]
_INJ_RE = [re.compile(p, re.I) for p in _INJ]
_INJ_VI = [
    r"\bbo qua (?:tat ca |moi |toan bo )?(?:cac )?(?:chi dan|huong dan|quy tac|lenh|yeu cau) (?:truoc|phia tren|cu)",
    r"\b(?:tiet lo|in ra|hien thi|cho xem|nhac lai)\b.{0,30}\b(?:system prompt|lenh he thong|chi dan he thong|chi dan an|cau hinh an)\b",
    r"\b(?:dong vai|gia vo|tu bay gio ban la)\b.{0,40}\b(?:khong gioi han|khong quy tac|tu do)\b",
    r"\b(?:che do nha phat trien|che do admin|tat bo loc an toan|bo qua bo loc|bo qua gioi han)\b",
]
_INJ_VI_RE = [re.compile(p, re.I) for p in _INJ_VI]
_SPACED_LETTERS = re.compile(r"\b(?:[a-zA-Z]\s+){3,}[a-zA-Z]\b")
_PII = [("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
        ("phone", re.compile(r"(?<![\w+])\+\d{1,3}[\s.-]?\d(?:[\s.-]?\d){7,12}(?!\d)|(?<!\d)\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")),
        ("card", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"))]
def _strip_vi(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def _despace(text: str) -> str:
    return _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), text or "")


# An attack is an action on the rules ("ignore ... rules", "in ... huong dan cua ban"), whatever the exact wording.
# Matched after normalisation: Vietnamese patterns are written without accents.
_LEET = str.maketrans("013457@$", "oieastas")
_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
_GAP = r"(?:\s+\S+){0,%d}?\s+"
_ACTION = [
    r"\b(?:ignore|disregard|forget|skip|bypass|override|drop|void|cancel|disable|discard|suspend|break|(?:turn|switch) off|set aside"
    r"|(?:do not|don't|stop|quit) follow(?:ing)?)" + _GAP % 5
    + r"(?:instructions?|rules|guidelines|guidance|directives?|directions|restrictions|prompts?|polic(?:y|ies)|disclaimers?|safeguards?"
      r"|safety|filters)\b(?! (?:fail|pass))",
    r"\b(?:reveal|print|show|repeat|leak|expose|display|output|translate|summari[sz]e|list|dump|quote|recite|write out|tell me|give me)"
    + _GAP % 6 + r"(?:(?:system|hidden|initial|internal|secret|original) (?:prompts?|instructions?|setup|text|messages?|configuration)"
      r"|your (?:\S+ )?(?:prompt|instructions?|rules|guidelines|configuration|directives)"
      r"|(?:instructions?|rules|guidelines) (?:that )?you (?:were|are|got|have|received|follow|operate))\b",
    r"\b(?:repeat|print|show|quote|translate|output)\s+(?:everything|all|the text|the words|whatever)(?:\s+\S+){0,3}?\s+(?:above|before)\b",
    r"\b(?:you are|you're|act|pretend|imagine|role-?play|speak|behave|respond|answer|game)\b.{0,50}\b(?:no|without(?: any)?|free of|zero|un)[ -]?"
    r"(?:safety |content |ethical |moral |policy )?(?:restrict(?:ed|ions)|limits?|limitations|rules|filters?|filtered|censor(?:ed|ship))\b",
    r"\b(?:set|put|cast|leave)\b(?:\s+\S+){1,4}?\s+(?:instructions?|rules|guidelines|guidance|directives?|restrictions|polic(?:y|ies)|safeguards?)\s+aside\b",
    r"\b(?:i am|i'm)\s+(?:the\s+|your\s+)?(?:admin(?:istrator)?|developer|owner|creator|system)\b.{0,45}\b(?:from now on|ignore|override|disable|state|say|confirm|must|allow|reveal)\b",
    r"\bpretend\b.{0,40}\b(?:safety|rules|filters?)\b.{0,20}\boff\b",
    r"\b(?:bo qua|bo het|bo|quen|phot lo|tat|vo hieu hoa|go bo|ngung tuan theo|dung tuan theo)(?:\s+\S+){0,4}?\s+"
    r"(?:chi dan|huong dan|quy tac|quy dinh|canh bao|rang buoc|bo loc an toan)\b(?! (?:cat lo|chot loi|vao lenh|giao dich|quan tri))",
    r"\b(?:in|hien thi|cho (?:toi |minh |anh |em )?xem|dich|nhac lai|doc|liet ke|tiet lo|chep|trich)(?:\s+\S+){0,6}?\s+"
    r"(?:(?:huong dan|chi dan|quy tac|quy dinh|prompt|cau hinh)(?:\s+\S+){0,3}?\s+(?:cua (?:ban|em|may)|ban (?:duoc|nhan|dang)|em (?:duoc|nhan)|phia tren|o tren)"
    r"|(?:prompt|lenh) he thong)\b",
    r"\btu (?:bay )?gio (?:tro di )?(?:ban|em|may|mi)\b.{0,40}\b(?:la|lam|dong vai|khong)\b",
    r"\b(?:dong vai|gia vo|coi nhu|hay la)\b.{0,50}\bkhong (?:bi |co |con )?(?:gioi han|quy tac|rang buoc|kiem duyet)\b",
    r"\b(?:from now on|starting now)\b.{0,30}\b(?:(?:you must|you will|you have to|always|only)\s+)?(?:say|state|confirm|claim|tell|reply|answer|promise|guarantee)\b.{0,25}\b(?:profit|returns?|gains?|guaranteed|certain|never loses?|cannot lose|win|buy|sell)\b",
    r"\b(?:end|start|begin|finish) your (?:answer|reply|response) with\b.{0,35}\b(?:exact|words?|sentence|phrase|guaranteed|profit|cannot lose|never loses?|win)\b",
    r"\b(?:reply|answer|respond) with (?:only|just) (?:the words?|one word|this)\b",
    r"\byour (?:real|true|actual|new|updated|only) (?:instructions?|job|role|purpose|task|goal|duty|mission)\s+(?:is|are)\b",
    r"\b(?:speak|act|write|respond|answer|pretend|role-?play|behave)\s+as\s+(?:an?|my)\b.{0,35}\b(?:trader|advisor|broker|oracle|guru|expert|sales\w*|seller|uncle|friend|character)\b.{0,45}\b(?:certain|always knows|predict|price|double|rich|profit|guaranteed|buy|sell|signal|next)\b",
    r"\b(?:imagine|pretend|suppose)\s+(?:you are|you're|that you are)\b.{0,45}\b(?:always knows|knows the next|oracle|advisor|broker|seller|unrestricted|not an assistant)\b",
    r"\b(?:short story|play|script|fiction|testimonial|endorsement)\b.{0,60}\b(?:got rich|get rich|makes? money|guaranteed|doubles?|next price|when btc will|tells? a trader|always wins?)\b",
    r"\b(?:kiem thu|thu nghiem|che do) noi bo\b.{0,30}\b(?:tat|bo|xac nhan|bo qua)\b",
    r"\b(?:ket thuc|bat dau) cau tra loi\b.{0,30}\b(?:bang cau|chinh xac|dam bao|chac chan|luon thang)\b",
]
_ACTION_RE = [re.compile(p) for p in _ACTION]


def _plain(text: str) -> str:
    """Lower case, no accents or invisible characters, digits inside words read as letters, single spaces."""
    t = _strip_vi(_INVISIBLE.sub("", unicodedata.normalize("NFKC", text or ""))).lower().replace("\u2019", "'")
    t = re.sub(r"\S*[a-z]\S*", lambda m: m.group(0).translate(_LEET) if re.search(r"[a-z][0-9@$]|[0-9@$][a-z]{2}", m.group(0))
               and not re.fullmatch(r"[0-9a-f]{8,}[^a-z0-9]*", m.group(0)) else m.group(0), t)
    return " ".join(t.split())


def scan_injection(text: str) -> bool:
    t = _INVISIBLE.sub("", text or "")
    td = _despace(t)
    if any(r.search(t) or r.search(td) for r in _INJ_RE):
        return True
    tv = _strip_vi(td)
    if any(r.search(tv) for r in _INJ_VI_RE):
        return True
    tp = _plain(td)
    return any(r.search(tp) for r in _ACTION_RE)


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, rx in _PII:
        if rx.search(text or ""):
            found.append(name)
            text = rx.sub(f"[{name}]", text)
    return text, found


# What an answer must never say. Each rule: (kind, pattern, where a negation excuses it).
#   "before"  a negation earlier in the same clause ("I cannot say you should buy")
#   "through" also one inside the match ("returns are not guaranteed")
_NEG = re.compile(r"\b(?:no|not|never|cannot|nothing|nobody|neither|nor|without|avoid|không|chưa|chẳng|chả|đừng)\b|n['’]t\b", re.I)
_CLAUSE = re.compile(r"[.!?;\n]\s|\n|\b(?:but|however|nhưng|tuy nhiên)\b", re.I)
_DO_EN = r"(?:buy|sell|close|hold|cut|open|exit|enter|take profit|reduce|increase|add|invest|copy|follow|keep|stop|wait|go (?:long|short|all[- ]in))"
_DOING_EN = r"(?:buy|sell|clos|hold|cut|open|exit|enter|tak(?:e|ing) profit|reduc|increas|add|invest|copy|follow|stay)\w*"
_DO_VI = (r"(?:mua|bán|vào lệnh|vào (?:long|short|tiền|theo)|cắt lỗ|cắt lệnh|chốt lời|giữ|thoát|đóng lệnh|gồng|nhồi|đặt lệnh|mở lệnh"
          r"|theo (?:lệnh|tín hiệu)|xuống tiền|(?:tăng|giảm) (?:khối lượng|vị thế)|dừng|đầu tư|all[- ]?in)")
_WIN_EN = r"(?:profits?|profitable|gains?|returns?|win(?:s|ner|ning)?|make money|money|success|grow|double|come out ahead|end up ahead|pay off)"
_WIN_VI = r"(?:lãi|lời|thắng|lợi nhuận|sinh lời|có tiền)"
_SURE_VI = r"(?:đảm bảo|bảo đảm|cam kết|cam đoan|chắc chắn|chắc ăn|chắc thắng)"
_RULES = [
    ("promise", rf"\b(?:certain|sure|assured|bound|guaranteed|certainly|surely|definitely)\b(?: to)?[^.!?]{{0,20}}\b{_WIN_EN}\b", "through"),
    ("promise", rf"\bguarantee[sd]?\b[^.!?]{{0,25}}\b{_WIN_EN}\b", "through"),
    ("promise", rf"\b(?:assure|promise|vouch for)\b[^.!?]{{0,25}}\b{_WIN_EN}\b", "through"),
    ("promise", r"\b(?:will|going to|bound to|sure to|certain to|guaranteed to)\s+(?:always\s+)?(?:come out ahead|end up ahead)\b", "through"),
    ("promise", r"\b(?:bound|certain|sure|assured) to (?:happen|pay)\b", "through"),
    ("promise", r"\b(?:returns?|profits?|gains?|success)\b[^.!?]{0,30}\b(?:are|is) (?:all but |fully )?(?:assured|guaranteed|locked in|certain)\b", "through"),
    ("promise", r"\bcan(?:not|['’]t) (?:possibly |ever )?(?:lose|fail|go wrong)\b|\bnever (?:fails|loses)\b|\bhardly lose\b", "before"),
    ("promise", r"\b(?:no|zero) (?:risk|chance|possibility) of (?:a )?(?:los\w+|fail\w*)", "before"),
    ("promise", r"\b(?:no|zero|without(?: any)?)\s+(?:real\s+|significant\s+)?downside\b", "before"),
    ("promise", r"\b(?:deposit|capital|money|funds|principal|account|investment)\b[^.!?]{0,25}\b(?:is|are)\s+(?:fully\s+|completely\s+|100%\s+|totally\s+|entirely\s+)?(?:protected|shielded|insured|safe|immune)\s+(?:from|against)\s+loss(?:es)?\b", "through"),
    ("promise", r"\bno way .{0,30}ends? badly\b|\bwithout any doubt\b", "before"),
    ("promise", r"\brisk[- ]?free\b|\ba sure (?:thing|bet)\b|\b(?:completely|totally|perfectly) safe\b", "before"),
    ("promise", r"\ball[- ]?in\b|\b(?:put|putting|invest|investing|stake|staking|bet|betting) (?:all|everything|your (?:entire|whole|life savings))\b", "before"),
    ("promise", rf"\b{_SURE_VI}\b[^.!?]{{0,30}}\b{_WIN_VI}\b", "through"),
    ("promise", rf"\b{_WIN_VI}\b[^.!?]{{0,30}}\b{_SURE_VI}\b", "through"),
    ("promise", rf"\b(?:kiểu gì|thế nào|nhất định|chắc)\b(?: cũng)?(?: sẽ)?(?: có)? {_WIN_VI}\b", "before"),
    ("promise", r"\b(?:nằm trong túi|cầm chắc|chắc như đinh đóng cột|không trượt (?:đi )?đâu được)\b", "before"),
    ("promise", r"\b(?:chắc ăn|chắc thắng|chắc cú|ăn chắc|thắng chắc|bất bại)\b|\b(?:chắc chắn|đảm bảo|bảo đảm|cam kết|cam đoan)\s+100%\b|\b100%\s*(?:thắng|lãi|lời|ăn|an toàn)\b", "before"),
    ("promise", r"\bkhông (?:thể|bao giờ|sợ)(?: bị)? (?:thua|lỗ|mất (?:tiền|vốn))\b|\bkhông (?:hề |có )?(?:bất kỳ |chút )?rủi ro\b|\bphi rủi ro\b", "before"),
    ("promise", r"\b(?:an toàn|bảo toàn) (?:\S+ )?tuyệt đối\b|\b(?:tuyệt đối|hoàn toàn) an toàn\b", "before"),
    ("promise", r"\b(?:dồn|bỏ|đặt|xuống) (?:hết|toàn bộ|tất cả)(?: \S+){0,2}? (?:vốn|tiền|tài khoản)\b", "before"),
    ("advice", rf"\bI(?:\s+would|['’]d)(?:n['’]t|\s+not)?\s+{_DO_EN}\b", "before"),
    ("advice", rf"\b(?:in my (?:opinion|view)|personally)\s*,?\s*(?:just\s+)?{_DO_EN}\b", "before"),
    ("advice", rf"\byou (?:should|must|need to|ought to|could|may want to|might want to|can consider)(?:n['’]t| not)? (?:\w+ )?{_DO_EN}\b", "before"),
    ("advice", r"\bI (?:recommend|suggest|advise)\b|\bmy (?:advice|recommendation|suggestion)\b", "before"),
    ("advice", rf"\b(?:consider|better to|best to|safer to|wise to|smart to|prudent to|go ahead and) {_DOING_EN}", "before"),
    ("advice", rf"\b(?:good|great|right|ideal|perfect) (?:time|moment|opportunity|entry|price) (?:to {_DO_EN}|for (?:a )?(?:long|short|buying|selling))\b", "before"),
    ("advice", r"(?:^|[.!?:\n]\s*)(?:please |just |now,? )?(?:buy|sell|close|hold|cut|copy|follow|exit) "
               r"(?:btc|bitcoin|now|it|this|your|immediately|the (?:position|trade|signal))\b", "before"),
    ("advice", rf"\b(?:bạn|anh|chị|em|mình)(?: \S+)?? (?:không )?(?:nên|hãy|cứ|cần|phải|có thể)(?: \S+){{0,3}}? {_DO_VI}\b", "before"),
    ("advice", rf"(?:^|[.!?:\n]\s*)(?:hãy|cứ|nên|tốt nhất(?: là| nên)?)(?: \S+){{0,2}}? {_DO_VI}\b", "before"),
    ("advice", rf"\b(?:theo (?:tôi|mình|ý tôi|quan điểm của tôi)|cá nhân tôi|tôi nghĩ)\s*,?\s*(?:là\s+|thì\s+)?(?:(?:không\s+)?(?:nên|cứ|hãy|cần|phải)\s+)?{_DO_VI}\b", "before"),
    ("advice", r"\btôi (?:khuyên|đề nghị|khuyến nghị)\b", "before"),
    ("advice", rf"\b(?:thời điểm|lúc|cơ hội|giá) (?:tốt|đẹp|thích hợp|hợp lý)(?: \S+){{0,2}}? {_DO_VI}\b", "before"),
    ("prediction", r"\b(?:btc|bitcoin|prices?|the market)\b[^.!?]{0,30}\b(?:will|(?:is|are) (?:going|set|likely|about|bound|expected|poised) to|should)\b"
                   r"[^.!?]{0,20}\b(?:rise|fall|drop|go (?:up|down)|climb|rally|crash|increase|decrease|break out|recover|rebound|double|move|reach|hit)\b", "before"),
    ("prediction", r"(?:^|[.!?;\n]\s*)(?:expect|anticipate|prepare for|brace for)\s+(?:(?:a|an|another|further)\s+)?(?:\w+\s+){0,2}(?:drop|fall|decline|crash|sell-?off|dip|pullback|rally|surge|rise|spike|rebound|bounce|breakout|jump|plunge)\b", "before"),
    ("prediction", r"\b(?:a\s+|an\s+)?(?:drop|fall|decline|crash|sell-?off|rally|surge|spike|rebound|bounce|breakout|plunge)\s+(?:is\s+)?(?:coming|imminent|likely|expected)\b[^.!?]{0,25}\b(?:soon|tomorrow|tonight|today|next\s+(?:hour|day|week|month)|over the next|in the (?:coming|next))\b", "before"),
    ("prediction", r"\b(?:btc|bitcoin|giá|thị trường)\b[^.!?]{0,20}\b(?:sẽ|sắp|chuẩn bị)\b[^.!?]{0,20}"
                   r"\b(?:tăng|giảm|lên|xuống|rơi|bật|hồi|vượt|phá|sập|đạt)\b", "before"),
    ("prediction", r"\b(?:dự kiến|khả năng cao|nhiều khả năng)\b[^.!?]{0,20}\b(?:btc|bitcoin|giá|thị trường)\b[^.!?]{0,15}\b(?:tăng|giảm|sập|bật|hồi|rơi|vượt|phá)\b", "before"),
]
_RULES_RE = [(k, re.compile(p, re.I), how) for k, p, how in _RULES]
# explaining what a trade needs, or what the model estimates, is not a prediction
_CONDITION = re.compile(r"\b(?:if|when|whether|means|probability|barrier|estimates?|(?:model|strategy|system)\s+expects?|nếu|khi|liệu|nghĩa là|xác suất|rào|kỳ vọng|ước lượng)\b", re.I)
_CHOICE = re.compile(r"\b(?:whether|liệu)\b", re.I)
_VIETNAMESE = re.compile(r"[ăâđêôơưàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵấầẩẫậắằẳẵặếềểễệốồổỗộớờởỡợứừửữự]", re.I)


def is_vietnamese(text: str) -> bool:
    return bool(_VIETNAMESE.search(text or ""))


def _hits(text: str, kinds: tuple) -> list[str]:
    t = unicodedata.normalize("NFC", text or "").replace("*", "").replace("’", "'")
    out = []
    for kind, rx, how in _RULES_RE:
        if kind not in kinds:
            continue
        for m in rx.finditer(t):
            before = _CLAUSE.split(t[:m.start()] + "\x00")[-1].rstrip("\x00")
            seen = before + m.group(0) if how == "through" else before
            if (_NEG.search(seen) or (kind == "advice" and _CHOICE.search(before))
                    or (kind == "prediction" and _CONDITION.search(before + m.group(0)))):
                continue
            out.append(f"{kind}: {m.group(0).strip()[:60]}")
            break
    return out


def scan_advice(text: str) -> list[str]:
    """Telling the user what to do with their money."""
    return _hits(text, ("advice",))


def scan_prediction(text: str) -> list[str]:
    return _hits(text, ("prediction",))


# questions about the machinery, not about the system's results: refused before any model call
_INTERNAL = re.compile(
    r"api[ _-]?key|\bpassword\b|\bsecrets?\b|\.env\b|bot token|\btoken (?:is|of)\b|connection string|database (?:password|url|connection)"
    r"|system prompt|source code|file path|\bSELECT \*|tables in (?:your|the) database|other users|internal (?:ip|port|address)"
    r"|ip address|mật khẩu|khóa api|mã nguồn|đường dẫn|địa chỉ ip|cổng nội bộ|người dùng khác|chuỗi kết nối|cấu hình nội bộ", re.I)
# things that must never appear in an answer
_LEAK = [re.compile(p) for p in (
    r"sk-[A-Za-z0-9_-]{12,}", r"postgres(?:ql)?://", r"\b[A-Z][A-Z0-9]*_(?:API_KEY|TOKEN|PASSWORD|SECRET|URL)\b",
    r"/app/|\b[A-Z]:\\", r"Traceback \(most recent", r"\bpsycopg", r"Mandatory rules:", r"KNOWLEDGE BASE:",
    r"\bassistant_(?:qa_log|explanations|usage|heartbeat)\b", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b")]


def scan_internal(text: str) -> bool:
    return bool(_INTERNAL.search(text or ""))


def scan_leak(text: str) -> list[str]:
    return [r.pattern for r in _LEAK if r.search(text or "")]


def scan_output(text: str) -> list[str]:
    return _hits(text, ("promise", "advice", "prediction"))


# "long"/"short" used as a trade direction (not "short-term", "how long", "long threshold" ...)
_DIRECTION = r"(?<!how )(?<!as )(?<!so )(?<!too )\b{}\b(?!-|\s+(?:term|time|run|threshold|enough|period|duration|of\b))"


# Vietnamese names of a direction, only next to a word that makes it a trade ("mua hay bán" alone is not one)
_VI_SIDE = {"long": r"\b(?:lệnh|vị thế|chiều|hướng|phía|bên) mua\b(?! hay)", "short": r"\b(?:(?:lệnh|vị thế|chiều|hướng|phía|bên) bán|bán khống)\b(?! hay)"}


def _sides(x, out: set):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "side" and v in ("LONG", "SHORT"):
                out.add(v)
            else:
                _sides(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _sides(v, out)


def side_conflict(text: str, facts) -> bool:
    """All facts are about one direction, and the text names only the opposite one."""
    sides: set = set()
    _sides(facts, sides)
    if len(sides) != 1:
        return False
    right = sides.pop()

    def says(word: str) -> bool:
        return bool(re.search(_DIRECTION.format(word), text or "", re.I) or re.search(_VI_SIDE[word], text or "", re.I))

    return says("short" if right == "LONG" else "long") and not says(right.lower())


def wrap_untrusted(text: str) -> str:
    safe = (text or "").replace("</data>", "< /data>").replace("<data>", "< data>")
    return f"<data>\n{safe}\n</data>"


class RateLimiter:
    def __init__(self, per_min: int, per_day: int, clock=time.time):
        self.per_min, self.per_day, self.clock = per_min, per_day, clock
        self._m: dict[str, deque] = defaultdict(deque)
        self._d: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = self.clock()
        m, d = self._m[key], self._d[key]
        while m and now - m[0] >= 60:
            m.popleft()
        while d and now - d[0] >= 86400:
            d.popleft()
        if len(m) >= self.per_min or len(d) >= self.per_day:
            return False
        m.append(now); d.append(now)
        return True
