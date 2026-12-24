import re

# Kata kunci peran non-target yang harus dibuang
NEGATIVE_PATTERN = re.compile(
    r'\b(data\s+entry|admin|administrasi|accounting|akuntansi|tax|perpajakan|pajak|'
    r'finance|keuangan|hr|human\s+resources|hrd|legal|hukum|customer\s+service|cs|'
    r'sales|penjualan|purchasing|pengadaan|driver|supir|kurir|courier|security|satpam|'
    r'ob|office\s*boy|cleaning|cleaner|spg|spb|waiter|waitress|barista|kasir|cashier|'
    r'teknisi|technician|dokter|doctor|crew|rider|mekanik|mechanic|'
    r'cnc|mesin|milling|lathe|woodworking|produksi|pabrik|manufaktur|manufacturing|'
    r'packaging|kemasan|bags|tas|furniture|mebel|interior|fashion|qc|quality\s*control)\b',
    re.IGNORECASE
)

# Indikator domain spesifik
MOBILE_PATTERN = re.compile(
    r'\b(android|ios|flutter|react\s*native|kotlin|swift|dart|'
    r'mobile\s*(?:dev(?:eloper)?|engineer|programmer|app(?:lication)?|software|front\s*end)|'
    r'(?:dev(?:eloper)?|engineer|programmer|app(?:lication)?)\s*mobile)\b',
    re.IGNORECASE
)
DATA_PATTERN = re.compile(
    r'\b(data\s*analyst|data\s*analis|data\s*scientist|data\s*science|data\s*engineer|'
    r'machine\s*learning|deep\s*learning|nlp|computer\s*vision|business\s*intelligence|'
    r'bi\s*analyst|bi\s*developer|power\s*bi|tableau|big\s*data|data\s*analytics|\bai\s*engineer)\b',
    re.IGNORECASE
)
MARKETING_PATTERN = re.compile(
    r'\b(digital\s*marketing|digital\s*marketer|social\s*media|sosial\s*media|medsos|seo|sem|content\s*marketing|'
    r'copywriter|copywriting|content\s*writer|performance\s*marketing|growth\s*marketing|'
    r'brand\s*marketing|influencer\s*marketing|marketing\s*communication|marcom|marketing\s*intern)\b',
    re.IGNORECASE
)

# Desain
DESIGNER_WORD_PATTERN = re.compile(r'\b(designer?|desain|design)\b', re.IGNORECASE)
UIUX_SPECIFIC = re.compile(r'\b(ui|ux|ui/ux|product|web|app|figma|interaction|user\s*experience|user\s*interface)\b', re.IGNORECASE)
GRAFIS_SPECIFIC = re.compile(
    r'\b(graphic|grafis|visual|creative|social\s*media|sosial\s*media|medsos|content|illustrator|illustration|motion|animat(?:or|ion)|video|3d)\b',
    re.IGNORECASE
)
UIUX_STANDALONE = re.compile(r'\b(ui\s*/?\s*ux|ui/ux|figma|ux\s*research(?:er)?|ux\s*writer)\b', re.IGNORECASE)
GRAFIS_STANDALONE = re.compile(r'\b(desain\s*grafis|graphic\s*design|motion\s*graphic|illustrator)\b', re.IGNORECASE)

# Web Dev
WEB_SPECIFIC = re.compile(
    r'\b(web\s*dev(?:eloper)?|frontend|front\s*end|backend|back\s*end|fullstack|full\s*stack|'
    r'laravel|react(?:js)?(?!\s*native)|vue(?:js)?|nextjs|node(?:js)?|php|django|golang|typescript|javascript|'
    r'ruby\s*on\s*rails|spring\s*boot|\.net|devops|api\s*dev(?:eloper)?)\b',
    re.IGNORECASE
)
DEV_GENERIC = re.compile(r'\b(software|programmer|developer|engineer|qa|tester)\b', re.IGNORECASE)

def classify_title(title: str) -> str | None:
    """
    Menentukan label kategori pekerjaan berdasarkan judul lowongan (title).
    
    Aturan:
    1. Cek kata 'designer' dulu:
       - ui/ux/product/web/app -> ui_ux
       - graphic/visual/creative/social media/content -> desain_grafis
    2. Buang judul dengan: data entry, admin, accounting, tax, finance, hr, legal, customer service, sales, purchasing -> return None
    3. Tambah software|programmer|developer|engineer|qa|tester ke web_dev (jika bukan mobile atau data).
    4. Jika judul cocok lebih dari satu label -> return 'needs_review'.
    5. Jika tidak cocok bidang mana pun -> return None.
    """
    if not title:
        return None

    t = title.strip()

    # Rule 2: Buang kata negatif peran non-target
    if NEGATIVE_PATTERN.search(t):
        return None

    matches = []

    is_mobile = bool(MOBILE_PATTERN.search(t))
    is_data = bool(DATA_PATTERN.search(t))
    is_marketing = bool(MARKETING_PATTERN.search(t))

    # Rule 1: Designer check
    is_designer_word = bool(DESIGNER_WORD_PATTERN.search(t))
    is_uiux = False
    is_grafis = False

    if is_designer_word:
        if UIUX_SPECIFIC.search(t):
            is_uiux = True
        if GRAFIS_SPECIFIC.search(t):
            is_grafis = True
    else:
        if UIUX_STANDALONE.search(t):
            is_uiux = True
        if GRAFIS_STANDALONE.search(t):
            is_grafis = True

    # Rule 3: Web Dev
    is_web = False
    if WEB_SPECIFIC.search(t):
        is_web = True
    elif DEV_GENERIC.search(t):
        # Generic dev words masuk web_dev jika bukan spesifik mobile/data
        if not is_mobile and not is_data:
            is_web = True
        elif is_mobile and re.search(r'\bweb\b', t, re.IGNORECASE):
            # Jika eksplisit ada kata Web dan Mobile sekaligus
            is_web = True

    if is_mobile:
        matches.append("mobile_dev")
    if is_data:
        matches.append("data_ai")
    if is_uiux:
        matches.append("ui_ux")
    if is_grafis:
        matches.append("desain_grafis")
    if is_marketing:
        matches.append("digital_marketing")
    if is_web:
        matches.append("web_dev")

    # Rule 4: Evaluasi jumlah kecocokan
    if len(matches) == 0:
        return None
    elif len(matches) == 1:
        return matches[0]
    else:
        return "needs_review"
