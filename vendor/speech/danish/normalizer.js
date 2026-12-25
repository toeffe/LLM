const ONES = ['nul','en','to','tre','fire','fem','seks','syv','otte','ni','ti','elleve','tolv','tretten','fjorten','femten','seksten','sytten','atten','nitten'];
const TENS = ['','','tyve','tredive','fyrre','halvtreds','tres','halvfjerds','firs','halvfems'];
const MONTHS = {1:'januar',2:'februar',3:'marts',4:'april',5:'maj',6:'juni',7:'juli',8:'august',9:'september',10:'oktober',11:'november',12:'december'};
const ORD = {1:'første',2:'anden',3:'tredje',4:'fjerde',5:'femte',6:'sjette',7:'syvende',8:'ottende',9:'niende',10:'tiende',11:'ellevte',12:'tolvte',13:'trettende',14:'fjortende',15:'femtende',16:'sekstende',17:'syttende',18:'attende',19:'nittende',20:'tyvende',30:'tredivte',40:'fyrrende',50:'halvtredsende',60:'tresindstyvende',70:'halvfjerdsindstyvende',80:'firsindstyvende',90:'halvfemsindstyvende',100:'hundrede'};
const ABBREV = [['f.eks.','for eksempel'],['f.eks','for eksempel'],['bl.a.','blandt andet'],['osv.','og så videre'],['dvs.','det vil sige'],['mio.','millioner'],['mia.','milliarder'],['pct.','procent'],['m.v.','med videre'],['mv.','med videre'],['nr.','nummer'],['kr.','kroner'],['kl.','klokken'],['ca.','cirka'],['dr.','doktor'],['hr.','hr'],['fr.','fru'],['fx','for eksempel'],['osv','og så videre']];

function under100(n) {
  if (n < 20) return ONES[n];
  const tens = Math.floor(n / 10), ones = n % 10;
  return ones ? `${ONES[ones]}og${TENS[tens]}` : TENS[tens];
}

export function cardinal(n) {
  n = Number(n);
  if (n < 0) return `minus ${cardinal(-n)}`;
  if (n < 100) return under100(n);
  if (n < 1000) {
    const h = Math.floor(n / 100), rest = n % 100;
    const head = h === 1 ? 'et hundrede' : `${ONES[h]} hundrede`;
    return rest ? `${head} og ${under100(rest)}` : head;
  }
  if (n < 1_000_000) {
    const t = Math.floor(n / 1000), rest = n % 1000;
    const head = t === 1 ? 'et tusind' : `${cardinal(t)} tusind`;
    return rest ? `${head} ${cardinal(rest)}` : head;
  }
  if (n < 1_000_000_000) {
    const m = Math.floor(n / 1_000_000), rest = n % 1_000_000;
    const head = m === 1 ? 'en million' : `${cardinal(m)} millioner`;
    return rest ? `${head} ${cardinal(rest)}` : head;
  }
  return String(n).split('').map(d => ONES[Number(d)]).join(' ');
}

export function ordinal(n) {
  if (ORD[n]) return ORD[n];
  if (n < 100) return `${cardinal(n % 10)}og${ORD[Math.floor(n / 10) * 10]}`;
  return `${cardinal(n)}ende`;
}

function expandDecimal(text) {
  const raw = text.replace('.', ',');
  const [whole, frac] = raw.split(',');
  const left = whole ? cardinal(Number(whole)) : 'nul';
  const digits = [...frac].filter(d => /\d/.test(d)).map(d => ONES[Number(d)]).join(' ');
  return `${left} komma ${digits}`.trim();
}

function expandNumberToken(token) {
  const raw = token.replace(/\s+/g, '');
  if (/^-?\d+,\d+$/.test(raw) || /^-?\d+\.\d{1,2}$/.test(raw)) {
    return (raw.startsWith('-') ? 'minus ' : '') + expandDecimal(raw.replace(/^-/, ''));
  }
  if (/^-?\d+$/.test(raw)) return cardinal(Number(raw));
  return token;
}

export function normalize(text) {
  let out = String(text || '').normalize('NFC')
    .replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&amp;/g, '&')
    .replace(/\u00a0/g, ' ').replace(/–/g, '—').replace(/−/g, '-')
    .replace(/[’‘´]/g, "'");
  out = out.replace(/(?<=\d)\.(?=\d{3}\b)/g, '');
  out = out.replace(/\//g, ' ').replace(/§/g, ' paragraf ').replace(/°/g, ' grader ')
    .replace(/%/g, ' procent ').replace(/\+/g, ' plus ').replace(/=/g, ' lig ')
    .replace(/\*/g, ' gange ').replace(/&/g, ' og ')
    .replace(/'/g, ' ').replace(/[<>]/g, ' ')
    .replace(/\$/g, ' dollar ').replace(/#/g, ' nummer ')
    .replace(/[•·⁄\[\]]/g, ' ').replace(/«/g, '"').replace(/»/g, '"');
  for (const [src, dst] of ABBREV) {
    const re = new RegExp(`(?<!\\w)${src.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?!\\w)`, 'gi');
    out = out.replace(re, dst);
  }
  const monthAlt = Object.values(MONTHS).join('|');
  out = out.replace(new RegExp(`(?<!\\w)(\\d{1,2})\\.\\s*(${monthAlt})(?:\\s+(\\d{4}))?(?!\\w)`, 'gi'), (_, d, month, year) => {
    const spoken = `${ordinal(Number(d))} ${month.toLowerCase()}`;
    return year ? `${spoken} ${cardinal(Number(year))}` : spoken;
  });
  out = out.replace(/(?<!\w)(\d{1,2})[./-](\d{1,2})(?:[./-](\d{2,4}))?(?!\w)/g, (all, d, m, y) => {
    const day = Number(d), month = Number(m);
    if (!MONTHS[month] || day < 1 || day > 31) return all;
    return `${ordinal(day)} ${MONTHS[month]}${y ? ` ${cardinal(Number(y))}` : ''}`;
  });
  out = out.replace(/(?<!\w)(?:kl\.?\s*)?(\d{1,2})[:.](\d{2})(?!\w)/g, (all, h, m, offset, src) => {
    const hour = Number(h), minute = Number(m);
    if (hour > 23 || minute > 59) return all;
    const spoken = minute === 0 ? cardinal(hour) : `${cardinal(hour)} ${cardinal(minute)}`;
    const before = src.slice(0, offset).trimEnd().toLowerCase();
    if (String(all).toLowerCase().startsWith('kl')) return `klokken ${spoken}`;
    if (before.endsWith('klokken')) return spoken;
    return `klokken ${spoken}`;
  });
  out = out.replace(/(?<!\w)(\d{1,3}(?:[.\s]\d{3})*(?:,\d{1,2})?|\d+(?:,\d{1,2})?)\s*(kr\.?|kroner|øre)\b/gi, (_, amount, unit) => {
    const clean = amount.replace(/[.\s]/g, '');
    if (clean.includes(',')) {
      const [whole, frac] = clean.split(',');
      const ore = Number((frac + '00').slice(0, 2));
      let spoken = `${cardinal(Number(whole || 0))} kroner`;
      if (ore) spoken += ` og ${cardinal(ore)} øre`;
      return spoken;
    }
    const n = Number(clean);
    const noun = unit.toLowerCase().startsWith('øre') ? 'øre' : (n === 1 ? 'krone' : 'kroner');
    return `${cardinal(n)} ${noun}`;
  });
  out = out.replace(/(?<!\w)(\d+(?:[.,]\d+)?)\s*procent/g, (_, n) => `${expandNumberToken(n)} procent`);
  out = out.replace(/(?<!\w)-?\d+(?:[.,]\d+)?(?!\w)/g, tok => expandNumberToken(tok));
  return out.replace(/\s+/g, ' ').trim();
}
