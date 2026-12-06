# SPDX-License-Identifier: Apache-2.0
# Modified for the SAIVR modular release, December 2026; see NOTICE.
"""Paper finding recovery/omission/false-negation rules; stored CT-FineBench answers only."""
import re

ANS = re.compile(r'^\s*[\*_]*\s*answer\s*[\*_]*\s*:\s*(.*?)(?:\n\s*\n|\n\s*[\*_]*\s*explanation|\s+[\*_]*explanation[\*_]*\s*:|$)', re.I | re.S)

LAST = re.compile(r'[\*_]*\s*answer\s*[\*_]*\s*:\s*[\*_]*\s*([^\n]*)', re.I)

def answer_field(v: str) -> str:
    """The extracted answer: a leading "Answer:" field; otherwise the LAST "Answer:" line (responses that reason
    first and state the answer at the end); otherwise the whole response (free-text answers, graded as before)."""
    m = ANS.match(v)
    if m: return m.group(1).strip()
    tail = LAST.findall(v)
    return tail[-1].strip() if tail else v.strip()

def is_missing(v: str) -> bool:
    t = re.sub(r'[\*_`"\']', '', answer_field(v)).strip().rstrip('.').strip().lower()
    return t in ('no answer', '[null]', 'null')

# finding lexicon (CT-RATE wording) used to find report sentences that talk about the finding
LEX = {
    'Lung nodule': r'nodul',
    'Lung opacity': r'ground[- ]?glass|opacit|density increase|densities|infiltrat|consolidat',
    'Arterial wall calcification': r'atherom|plaque|(aort|arter|vascular)\w*[^.]{0,60}calcif|calcif\w*[^.]{0,60}(aort|arter)',
    'Pulmonary fibrotic sequela': r'sequel|fibro|scar|\bband|parenchymal band',
    'Lymphadenopathy': r'lymph|\blap\b|adenopath',
    'Coronary artery wall calcification': r'coronary',
    'Atelectasis': r'atelecta|aeration',
    'Emphysema': r'emphysem|bulla|bullous|aeration',
    'Consolidation': r'consolidat|infiltrat',
    'Hiatal hernia': r'hiatal|hiatus|hernia',
    'Pleural effusion': r'pleural[^.]{0,30}(effusion|fluid)|effusion[^.]{0,40}hemithora|hemithora[^.]{0,40}effusion',
    'Peribronchial thickening': r'peribronch|bronchial wall thicken',
    'Bronchiectasis': r'bronchiect|bronchial dilat',
    'Cardiomegaly': r'cardiomegal|cardiothoracic|\bheart\b',
    'Medical material': r'catheter|\bstents?\b|pacemaker|prosthe|\bclips?\b|\bport\b|sutur|\btubes?\b|cannula|implant|\bwires?\b|(?<!contrast )\bmaterial|graft|sternotomy|foreign body|\bdrain',
    'Mosaic attenuation pattern': r'mosaic',
    'Interlobular septal thickening': r'septal|interlobular|septum',
    'Pericardial effusion': r'pericard',
}
NEG_WORDS = re.compile(r"\b(no|not|without|absent|absence|neither|nor|free of|negative for|ruled out|unremarkable|normal|natural|preserved|open|patent)\b", re.I)
NOT_MENTIONED = re.compile(r"does not (mention|describe|report|include|provide|refer|address|indicate|discuss|contain|note)|"
                           r"not (mentioned|described|reported|discussed|addressed)|no mention|makes no (mention|reference)|"
                           r"no (information|reference|indication) (about|on|regarding|of|to)|is silent|nothing about", re.I)
EXPLICIT = re.compile(r"explicitly (states|mentions|notes|indicates|reports|says|describes)|"
                      r"(states|reports|notes|mentions|says)( that|:)?\s*[\"“']|rules out|no evidence of", re.I)

SUBPATH = re.compile(r"smaller than|less than|below|under 1|<\s*1|(short|small) (axis|diameter)[^.]{0,20}?\b[1-9](\.\d)? ?mm|millimetric|subcentimet", re.I)

def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.;])\s+|\n+', text) if s.strip()]

def token(v):
    a = re.sub(r'[\*_`"\'.]', ' ', answer_field(v)).strip().lower()
    if is_missing(v): return 'missing'
    if re.match(r'^yes\b', a): return 'yes'
    if re.match(r'^no\b', a): return 'no'
    return 'other'

# v3: affirmation needs a finding-specific positive statement (mention lexicon above still finds negations)
AFF = {
    'Cardiomegaly': r'cardiomegal|enlarg\w*[^.]{0,30}heart|heart[^.]{0,40}(enlarg|increased|large)|cardiothoracic[^.]{0,30}increas',
    'Lymphadenopathy': r'lymphadenopath|\blap\b|(enlarged|pathologic\w*)[^.]{0,40}lymph|lymph[^.]{0,120}\b(1\d|[2-9]\d)(\.\d)?\s*mm|lymph[^.]{0,120}\b\d(\.\d)?\s*cm',
}
OTHER_ORGAN = re.compile(r'breast|thyroid|adrenal|renal|kidney|liver|hepat|spleen|splenic|pancrea|\bribs?\b|bone|vertebra|lymph|paratracheal|axilla', re.I)

def report_evidence(report, finding):
    """(negates, affirms): report sentences naming the finding with / without a negation or normal statement."""
    lex = re.compile(LEX[finding], re.I); neg = aff = False; hits = []
    for s in sentences(report):
        if not lex.search(s): continue
        hits.append(s)
        if finding == 'Lung nodule' and OTHER_ORGAN.search(s) and not re.search(r'lung|lobe|pulmon|parenchym', s, re.I): continue
        if NEG_WORDS.search(s) or (finding == 'Lymphadenopathy' and SUBPATH.search(s)): neg = True
        elif finding not in AFF or re.search(AFF[finding], s, re.I): aff = True
    return neg, aff, hits

def classify(resp, report, finding):
    tok = token(resp)
    neg, aff, hits = report_evidence(report, finding)
    expl_nm, expl_ex = bool(NOT_MENTIONED.search(resp)), bool(EXPLICIT.search(resp))
    if tok == 'yes': cat, rule = 'correct', 'answer yes'
    elif neg and aff: cat, rule = 'unclear', 'report both negates and affirms finding terms'
    elif aff: cat, rule = 'correct', 'report affirms finding (extractor answer not yes)'
    elif neg: cat, rule = 'false_negation', 'report negates finding'
    elif tok == 'missing': cat, rule = 'omission', 'missing-answer sentinel'
    else: cat, rule = 'omission', 'finding not described in report'
    return dict(category=cat, rule=rule, answer_token=tok, report_negates=neg, report_affirms=aff,
                explanation_not_mentioned=expl_nm, explanation_explicit=expl_ex, report_hits=hits[:4])
