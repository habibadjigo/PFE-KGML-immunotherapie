// Soutenance PFE — registre éditorial, palette orchidée
const pptxgen = require("pptxgenjs");
const p = new pptxgen();
p.layout = "LAYOUT_WIDE";                                   // 13.33 x 7.5

const IVORY = "FFFDFD", ORCHID = "D95C86", BLUSH = "F7DDE5", PLUM = "59283D",
      GLACIER = "A9D5DD", INK = "202735", GREY = "8F98A6", MIST = "F2F4F6",
      W = 13.33, H = 7.5, F = "Calibri";

// ---------- constellation de points, très discrète ----------
function dots(s, cx, cy, r, n, col, opa) {
  for (let i = 0; i < n; i++) {
    const a = Math.random() * 6.283, d = Math.sqrt(Math.random()) * r;
    const x = cx + Math.cos(a) * d, y = cy + Math.sin(a) * d * 0.75;
    const t = 0.035 + Math.random() * 0.055;
    if (x > 0 && x < W - t && y > 0 && y < H - t)
      s.addShape("ellipse", {x, y, w: t, h: t, fill: {color: col, transparency: opa},
        line: {type: "none"}});
  }
}

// ---------- gabarit de section ----------
function slide(num, label) {
  const s = p.addSlide();
  s.background = {color: IVORY};
  if (num) {
    s.addText(num, {x: 0.72, y: 0.42, w: 0.5, h: 0.3, fontFace: F, fontSize: 12,
      bold: true, color: ORCHID, charSpacing: 1});
    s.addText(label.toUpperCase(), {x: 1.18, y: 0.42, w: 9, h: 0.3, fontFace: F,
      fontSize: 11, bold: true, color: ORCHID, charSpacing: 2.5});
  }
  return s;
}

// ---------- titre éditorial : tableau [texte, accentué?] ----------
function titre(s, parts, y = 1.15, size = 30) {
  s.addText(parts.map(([t, acc]) => ({text: t,
    options: {color: acc ? ORCHID : PLUM, bold: true, fontSize: size, fontFace: F, breakLine: false}})),
    {x: 0.72, y, w: 11.9, h: 1.5, valign: "top", lineSpacingMultiple: 1.08});
}

function note(s, txt, y) {
  s.addText(txt, {x: 0.72, y, w: 11.9, h: 0.5, fontFace: F, fontSize: 13.5, color: INK});
}

// ---------- pastille chiffre ----------
function pastille(s, x, y, d, gros, legende, col, fill) {
  s.addShape("ellipse", {x, y, w: d, h: d, fill: {color: fill}, line: {type: "none"}});
  s.addText(gros, {x, y: y + d / 2 - 0.45, w: d, h: 0.6, align: "center", fontFace: F,
    fontSize: 34, bold: true, color: col});
  s.addText(legende, {x, y: y + d / 2 + 0.12, w: d, h: 0.35, align: "center", fontFace: F,
    fontSize: 13, color: INK});
}

// ---------- bloc statistique rectangulaire ----------
function stat(s, x, y, w, gros, legende, col, fill) {
  s.addShape("roundRect", {x, y, w, h: 1.55, rectRadius: 0.05, fill: {color: fill}, line: {type: "none"}});
  s.addText(gros, {x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.7, fontFace: F, fontSize: 30,
    bold: true, color: col});
  s.addText(legende, {x: x + 0.25, y: y + 0.92, w: w - 0.5, h: 0.5, fontFace: F, fontSize: 12.5,
    color: INK});
}

function puces(s, items, opt) {
  s.addText(items.map(it => ({text: it.t, options: {bullet: {code: "2013", indent: 12},
    bold: !!it.b, color: it.c || INK, breakLine: true, paraSpaceAfter: 9,
    fontSize: opt.fs || 13, fontFace: F}})),
    {x: opt.x, y: opt.y, w: opt.w, h: opt.h, valign: "top"});
}

function fig(s, nom, x, y, w) {
  const SZ = {fig1_interne_heldout: [1739, 570], fig4_couverture: [1247, 497],
              fig2_forest_cohortes_A: [2240, 602], fig5_stabilite: [1697, 542],
              fig7_puissance: [1418, 527], fig6_multiseed: [1080, 450],
              figA: [2040, 630], figB: [1860, 585], figC: [1110, 510], figD: [1646, 525],
              fig11_roc: [2314, 533], fig13_confusion: [2168, 920], fig15_importances: [2396, 695],
              fig18_tabpfn: [972, 512]};
  const [pw, ph] = SZ[nom];
  const h = w * ph / pw;
  s.addImage({path: nom + ".png", x, y, w, h});
  return h;
}

// ================================================== 1. COUVERTURE
let s = p.addSlide();
s.background = {color: IVORY};
dots(s, 11.2, 2.0, 2.6, 130, ORCHID, 78);
dots(s, 12.0, 5.4, 1.9, 70, GLACIER, 72);
s.addText("MÉMOIRE DE FIN D'ÉTUDES  ·  M2 IA & DATA SCIENCE", {x: 0.72, y: 1.35, w: 9, h: 0.3,
  fontFace: F, fontSize: 11.5, bold: true, color: ORCHID, charSpacing: 2.5});
s.addText([
  {text: "Où faut-il injecter\n", options: {color: PLUM, bold: true, fontSize: 40, fontFace: F}},
  {text: "la connaissance biologique", options: {color: ORCHID, bold: true, fontSize: 40, fontFace: F}},
  {text: "\ndans un modèle ?", options: {color: PLUM, bold: true, fontSize: 40, fontFace: F}}],
  {x: 0.72, y: 1.85, w: 9.2, h: 2.6, valign: "top", lineSpacingMultiple: 1.06});
s.addShape("rect", {x: 0.72, y: 4.55, w: 1.5, h: 0.045, fill: {color: ORCHID}, line: {type: "none"}});
s.addText("Machine learning aveugle contre machine learning guidé\npour la prédiction de la réponse à l'immunothérapie",
  {x: 0.72, y: 4.78, w: 8.4, h: 0.8, fontFace: F, fontSize: 15, color: INK, lineSpacingMultiple: 1.15});
s.addText("Habiba Djigo", {x: 0.72, y: 6.0, w: 6, h: 0.35, fontFace: F, fontSize: 15,
  bold: true, color: ORCHID});
s.addText("AIVANCITY  ·  Encadrante : Anuradha Kar  ·  2026", {x: 0.72, y: 6.35, w: 8, h: 0.35,
  fontFace: F, fontSize: 12.5, color: GREY});

// ================================================== 2. PROBLÈME CLINIQUE
s = slide("01", "Le problème clinique");
titre(s, [["Même traitement.\nPatients différents.\nRésultats différents.", false]], 1.05, 30);
s.addShape("roundRect", {x: 0.72, y: 3.55, w: 5.6, h: 1.5, rectRadius: 0.05,
  fill: {color: "EDF6F8"}, line: {type: "none"}});
s.addText("RÉPOND", {x: 0.95, y: 3.75, w: 3, h: 0.3, fontFace: F, fontSize: 11.5, bold: true,
  color: "3E7C8A", charSpacing: 2});
s.addText("20 à 30 % des patients tirent un bénéfice de l'immunothérapie anti-PD-1/PD-L1.",
  {x: 0.95, y: 4.1, w: 5.1, h: 0.8, fontFace: F, fontSize: 13, color: INK});
s.addShape("roundRect", {x: 6.55, y: 3.55, w: 5.6, h: 1.5, rectRadius: 0.05,
  fill: {color: BLUSH}, line: {type: "none"}});
s.addText("NE RÉPOND PAS", {x: 6.78, y: 3.75, w: 4, h: 0.3, fontFace: F, fontSize: 11.5,
  bold: true, color: ORCHID, charSpacing: 2});
s.addText("Les 70 à 80 % restants subissent la toxicité et le coût sans bénéfice.",
  {x: 6.78, y: 4.1, w: 5.1, h: 0.8, fontFace: F, fontSize: 13, color: INK});
s.addText([{text: "Pourquoi ? ", options: {bold: true, color: ORCHID, fontSize: 17, fontFace: F}},
  {text: "Prédire la réponse avant de traiter est un enjeu clinique réel.",
   options: {color: INK, fontSize: 15, fontFace: F}}],
  {x: 0.72, y: 5.6, w: 11.9, h: 0.5});

// ================================================== 3. DÉFI DES DONNÉES
s = slide("02", "Le défi des données");
dots(s, 12.2, 6.3, 1.6, 60, BLUSH, 55);
titre(s, [["Beaucoup de gènes.\n", false], ["Très peu de patients.", true]], 1.05, 30);
pastille(s, 1.3, 3.05, 2.7, "31 085", "gènes mesurés", ORCHID, BLUSH);
s.addText("contre", {x: 4.35, y: 4.2, w: 1.2, h: 0.4, align: "center", fontFace: F,
  fontSize: 13, color: GREY});
pastille(s, 5.7, 3.05, 2.7, "298", "patients étiquetés", "3E7C8A", "EDF6F8");
s.addShape("roundRect", {x: 9.0, y: 3.35, w: 3.6, h: 2.1, rectRadius: 0.05,
  fill: {color: MIST}, line: {type: "none"}});
s.addText("Le vrai sujet", {x: 9.28, y: 3.55, w: 3.1, h: 0.3, fontFace: F, fontSize: 11.5,
  bold: true, color: PLUM, charSpacing: 2});
s.addText("Dans ce régime, un modèle peut minimiser sa perte en apprenant des corrélations propres à l'échantillon — qui ne valent rien ailleurs.",
  {x: 9.28, y: 3.92, w: 3.1, h: 1.4, fontFace: F, fontSize: 12.5, color: INK});
s.addShape("rect", {x: 0.72, y: 6.05, w: 11.9, h: 0.02, fill: {color: BLUSH}, line: {type: "none"}});
s.addText("68 RÉPONDEURS  ·  22,8 %  ·  CLASSES DÉSÉQUILIBRÉES", {x: 0.72, y: 6.2, w: 11.9, h: 0.35,
  align: "center", fontFace: F, fontSize: 11.5, bold: true, color: ORCHID, charSpacing: 2});

// ================================================== 4. DEUX APPROCHES
s = slide("03", "Deux approches");
titre(s, [["Une seule différence entre les deux bras.", false]], 1.05, 28);
s.addShape("roundRect", {x: 0.72, y: 2.35, w: 5.5, h: 3.5, rectRadius: 0.06,
  fill: {color: MIST}, line: {type: "none"}});
s.addText("AVEUGLE", {x: 1.0, y: 2.6, w: 4.9, h: 0.4, fontFace: F, fontSize: 19, bold: true, color: GREY});
s.addText("piloté par les données", {x: 1.0, y: 3.0, w: 4.9, h: 0.3, fontFace: F, fontSize: 12.5, color: INK});
s.addText("SelectKBest sur l'ensemble du transcriptome : les 51 gènes les plus corrélés à la réponse.\n\nLa sélection est refaite dans chaque pli de validation croisée, et ajustée sur les seuls patients d'entraînement pour l'évaluation externe.",
  {x: 1.0, y: 3.5, w: 4.9, h: 2.0, fontFace: F, fontSize: 12.5, color: INK});
s.addShape("roundRect", {x: 6.9, y: 2.35, w: 5.7, h: 3.5, rectRadius: 0.06,
  fill: {color: BLUSH}, line: {type: "none"}});
s.addText("GUIDÉ", {x: 7.18, y: 2.6, w: 5.1, h: 0.4, fontFace: F, fontSize: 19, bold: true, color: ORCHID});
s.addText("piloté par la connaissance", {x: 7.18, y: 3.0, w: 5.1, h: 0.3, fontFace: F, fontSize: 12.5, color: INK});
s.addText("51 gènes issus de cinq signatures immunitaires validées, fixés avant tout accès aux labels.\n\nMême modèle, même prétraitement, même protocole d'évaluation.",
  {x: 7.18, y: 3.5, w: 5.1, h: 2.0, fontFace: F, fontSize: 12.5, color: INK});
s.addText([{text: "Un troisième bras de contrôle : ", options: {bold: true, color: PLUM, fontFace: F, fontSize: 14}},
  {text: "51 gènes tirés au hasard. Il sépare ce que la biologie apporte de ce qu'apporte le simple fait de ne pas faire de sélection supervisée.",
   options: {color: INK, fontFace: F, fontSize: 14}}],
  {x: 0.72, y: 6.15, w: 11.9, h: 0.6});

// ================================================== 5. LES SIGNATURES
s = slide("04", "La connaissance injectée");
titre(s, [["Cinq signatures immunitaires,\n51 gènes, ", false], ["une direction attendue.", true]], 1.05, 28);
const sig = [["GEP", "tumeur inflammée", "18 gènes", "favorise"],
             ["TGF-β", "exclusion immunitaire", "19 gènes", "défavorise"],
             ["CD8", "lymphocytes effecteurs", "8 gènes", "favorise"],
             ["CYT", "activité cytolytique", "2 gènes", "favorise"],
             ["Treg", "lymphocytes régulateurs", "6 gènes", "libre"]];
sig.forEach((v, i) => {
  const x = 0.72 + i * 2.42;
  s.addShape("roundRect", {x, y: 2.9, w: 2.2, h: 2.4, rectRadius: 0.06,
    fill: {color: i === 1 ? "EDF6F8" : BLUSH}, line: {type: "none"}});
  s.addText(v[0], {x, y: 3.15, w: 2.2, h: 0.5, align: "center", fontFace: F, fontSize: 20,
    bold: true, color: i === 1 ? "3E7C8A" : ORCHID});
  s.addText(v[1], {x: x + 0.15, y: 3.7, w: 1.9, h: 0.6, align: "center", fontFace: F,
    fontSize: 11.5, color: INK});
  s.addText(v[2], {x, y: 4.35, w: 2.2, h: 0.3, align: "center", fontFace: F, fontSize: 11,
    color: GREY});
  s.addText(v[3].toUpperCase(), {x, y: 4.72, w: 2.2, h: 0.3, align: "center", fontFace: F,
    fontSize: 10.5, bold: true, color: PLUM, charSpacing: 1.5});
});
note(s, "La direction attendue est pré-spécifiée : la biologie dit quels gènes comptent et dans quel sens.", 5.75);

// ================================================== 6. RÉSULTAT INTERNE
s = slide("05", "Résultats — dans le domaine");
titre(s, [["Sur le cancer d'entraînement,\n", false], ["aucun avantage démontrable.", true]], 1.05, 28);
stat(s, 0.72, 3.15, 3.4, "0,608", "AUC du bras aveugle", GREY, MIST);
stat(s, 4.42, 3.15, 3.4, "0,701", "AUC du bras guidé (meilleur cas)", ORCHID, BLUSH);
stat(s, 8.12, 3.15, 4.5, "0 sur 7", "modèles avec un écart significatif", PLUM, MIST);
puces(s, [
  {t: "L'écart est positif pour les sept familles de modèles, et significatif pour aucune.", b: true},
  {t: "Sur le held-out scellé de 60 patients, aucune différence n'est significative et le signe varie selon le modèle."},
  {t: "L'analyse de puissance explique pourquoi : ce dispositif ne pouvait détecter qu'un écart de +0,110 en interne et +0,208 sur le held-out. Un résultat nul n'y est pas une réfutation."},
], {x: 0.72, y: 5.05, w: 11.9, h: 1.7, fs: 13.5});

// ================================================== 7. RÉSULTAT EXTERNE
s = slide("06", "Résultats — hors du domaine");
titre(s, [["L'avantage apparaît ", false], ["hors\nde la cohorte d'entraînement.", true]], 1.02, 27);
let fh = fig(s, "fig2_forest_cohortes_A", 0.72, 2.55, 7.5);
puces(s, [
  {t: "ElasticNet +0,149 (q = 0,037)", b: true, c: ORCHID},
  {t: "Régression logistique +0,138 (q = 0,047)", b: true, c: ORCHID},
  {t: "SignatureNet +0,124 (q = 0,012) — six cohortes positives sur six", b: true, c: ORCHID},
  {t: "TabPFN +0,084 · Random Forest +0,072 · XGBoost +0,017 · MLP −0,023 — tous non significatifs"},
  {t: "Trois modèles sur sept survivent à la correction pour tests multiples, et tous trois sont fortement contraints."},
  {t: "Par cohorte : Kim +0,162 · Rose +0,145 · Gide +0,134 · Liu +0,102 · IMmotion150 +0,060 · Riaz −0,177."},
], {x: 8.5, y: 2.65, w: 4.1, h: 4.3, fs: 12});

// ================================================== 7b. COHORTE OU CANCER
s = slide("07", "Cohorte ou cancer ?");
titre(s, [["L'échec de l'aveugle n'attend pas\nle changement de ", false], ["cancer", true], [".", false]], 1.02, 24);
fh = fig(s, "figD", 0.72, 2.5, 11.0);
puces(s, [
  {t: "Rose est une cohorte de vessie, comme l'entraînement : le modèle y change de cohorte et de plateforme, mais pas de maladie. Les cinq autres changent aussi de cancer.", b: true},
  {t: "L'hypothèse d'un gain plus grand à cancer constant n'est PAS soutenue : les écarts sont comparables, et légèrement inférieurs sur Rose pour les modèles où l'effet est net.", c: PLUM},
  {t: "Mais l'aveugle est à 0,517 sur Rose contre 0,500 ailleurs — proche du hasard dans les deux cas, même à cancer identique. Le guidé tient à 0,619 puis 0,575. Une seule cohorte urothéliale : lecture exploratoire."},
], {x: 0.72, y: 6.0, w: 11.9, h: 1.25, fs: 12});

// ================================================== 8. LE CONTRÔLE
s = slide("08", "Le contrôle décisif");
titre(s, [["La biologie, ou ", false], ["n'importe quels 51 gènes", true], [" ?", false]], 1.02, 28);
note(s, "Un gain contre le panel statistique ne prouve pas que la biologie serve : il peut prouver que la sélection statistique nuit. On refait donc la comparaison avec des panels tirés au hasard.", 2.15);
stat(s, 0.72, 3.15, 3.75, "+0,166", "panel guidé contre panel aveugle", ORCHID, BLUSH);
stat(s, 4.75, 3.15, 3.75, "+0,066", "moyenne de 5 panels aléatoires", GREY, MIST);
stat(s, 8.78, 3.15, 3.84, "≈ 0,47", "AUC externe du panel aveugle", PLUM, MIST);
puces(s, [
  {t: "Le panel guidé est à quatre écarts-types au-dessus des panels aléatoires : la biologie apporte bien quelque chose.", b: true, c: ORCHID},
  {t: "Mais les panels aléatoires battent eux aussi le panel statistique, dont la discrimination externe est proche du hasard. Une part de « l'avantage du guidage » est un désavantage de la sélection supervisée : restreindre l'espace aide déjà, le restreindre avec de la biologie aide davantage.", b: true},
  {t: "Sur ses 51 gènes, un seul appartient à une signature immunitaire ; plusieurs relèvent du cycle cellulaire — CCNA2, CHAF1B, CENPL, DSN1. Cohérent avec l'hypothèse d'un raccourci de prolifération propre à la cohorte, sans analyse d'enrichissement formelle."},
], {x: 0.72, y: 5.05, w: 11.9, h: 1.9, fs: 13});

// ================================================== 9. STABILITÉ
s = slide("09", "Stabilité de la sélection");
titre(s, [["La sélection statistique\n", false], ["échantillonne du bruit.", true]], 1.05, 28);
fh = fig(s, "fig5_stabilite", 0.72, 2.75, 8.3);
puces(s, [
  {t: "Jaccard 0,046", b: true, c: GREY},
  {t: "en sélection libre : 1 674 gènes distincts pour 51 places sur 100 rééchantillonnages."},
  {t: "Jaccard 0,407", b: true, c: ORCHID},
  {t: "dans le prior biologique — même algorithme, seul l'espace de recherche change."},
  {t: "Et ce sont les bons gènes : TGFB1 97 %, IFNG 92 %, CXCL9 89 %, STAT1 82 %. En sélection libre, le seul gène stable est un locus non caractérisé."},
], {x: 9.25, y: 2.9, w: 3.4, h: 4.0, fs: 12});

// ================================================== 10. OÙ INJECTER
s = slide("10", "Où injecter la connaissance ?");
titre(s, [["Six points d'injection,\n", false], ["six variantes parallèles.", true]], 1.02, 27);
fh = fig(s, "figA", 0.72, 2.6, 11.0);
s.addText([{text: "Attention à la lecture : ", options: {bold: true, color: PLUM, fontFace: F, fontSize: 13}},
  {text: "ces variantes ne forment pas une échelle. Chacune ajoute un mécanisme unique aux variables guidées, jamais les précédents. Le classement est catégoriel, pas ordinal.",
   options: {color: INK, fontFace: F, fontSize: 13}}],
  {x: 0.72, y: 6.35, w: 11.9, h: 0.6});

// ================================================== 11. CONTRÔLES NÉGATIFS
s = slide("11", "Contrôles négatifs");
titre(s, [["Remplacer la biologie par du hasard,\net regarder ", false], ["ce qui survit.", true]], 1.02, 26);
const ctrl = [["Panel de 51 gènes", "+0,166", "+0,066 ± 0,025", "tient — 4 écarts-types", ORCHID, BLUSH],
              ["Masque gène→signature", "+0,044", "−0,074 à +0,095", "ne tient pas", GREY, MIST],
              ["Prior de poids", "0,664", "0,549 permuté", "tient — le sens, pas l'amplitude", ORCHID, BLUSH]];
ctrl.forEach((c, i) => {
  const y = 2.75 + i * 1.25;
  s.addShape("roundRect", {x: 0.72, y, w: 11.9, h: 1.05, rectRadius: 0.05,
    fill: {color: c[5]}, line: {type: "none"}});
  s.addText(c[0], {x: 1.0, y: y + 0.32, w: 3.3, h: 0.4, fontFace: F, fontSize: 14, bold: true, color: INK});
  s.addText(c[1], {x: 4.4, y: y + 0.28, w: 1.8, h: 0.45, align: "center", fontFace: F,
    fontSize: 19, bold: true, color: c[4]});
  s.addText("vrai", {x: 4.4, y: y + 0.7, w: 1.8, h: 0.25, align: "center", fontFace: F,
    fontSize: 10.5, color: GREY});
  s.addText(c[2], {x: 6.3, y: y + 0.33, w: 2.6, h: 0.4, align: "center", fontFace: F,
    fontSize: 14, color: GREY});
  s.addText("aléatoire", {x: 6.3, y: y + 0.7, w: 2.6, h: 0.25, align: "center", fontFace: F,
    fontSize: 10.5, color: GREY});
  s.addText(c[3], {x: 9.1, y: y + 0.33, w: 3.3, h: 0.4, fontFace: F, fontSize: 13,
    bold: true, color: c[4]});
});
note(s, "C'est ce contrôle qui distingue un résultat d'un artefact. Deux mécanismes sur trois ne le passent pas.", 6.35);

// ================================================== 12. ABLATION
s = slide("12", "Ablation");
titre(s, [["Le modèle le plus simple\n", false], ["gagne.", true]], 1.05, 28);
const abl = [["Variables guidées + régression logistique", 0.632, ORCHID],
             ["Réseau dense comparable", 0.580, GREY],
             ["Masque seul, signes libres", 0.540, GREY],
             ["Masque + contraintes de signe", 0.526, GREY],
             ["Aveugle supervisé (référence)", 0.468, PLUM]];
abl.forEach((a, i) => {
  const y = 2.85 + i * 0.72;
  s.addText(a[0], {x: 0.72, y, w: 5.4, h: 0.45, fontFace: F, fontSize: 13.5,
    color: INK, bold: i === 0, valign: "middle"});
  const wmax = 5.0, wbar = wmax * (a[1] - 0.42) / (0.65 - 0.42);
  s.addShape("roundRect", {x: 6.3, y: y + 0.08, w: wbar, h: 0.32, rectRadius: 0.03,
    fill: {color: i === 0 ? ORCHID : (i === 4 ? PLUM : "D5DAE0")}, line: {type: "none"}});
  s.addText(String(a[1]).replace(".", ","), {x: 6.35 + wbar, y, w: 1.0, h: 0.45,
    fontFace: F, fontSize: 13, bold: true, color: i === 0 ? ORCHID : INK, valign: "middle"});
});
s.addText("AUC EXTERNE MOYENNE, SUR LES MÊMES 51 GÈNES GUIDÉS", {x: 6.3, y: 6.5, w: 6.3, h: 0.3,
  fontFace: F, fontSize: 10.5, bold: true, color: GREY, charSpacing: 1.5});
note(s, "Chaque élément d'architecture ajouté fait perdre du transfert. SignatureNet ne se justifie pas par la performance — sa valeur est l'interprétabilité.", 6.85);

// ================================================== 13. CE QU'ON A CORRIGÉ
s = slide("13", "Corrections méthodologiques");
titre(s, [["Trois défauts trouvés\n", false], ["dans notre propre travail.", true]], 1.05, 27);
const corr = [["Fuite de sélection", "SelectKBest ajusté avant la validation croisée : le panel avait vu les labels des plis de test.", "AUC interne gonflée de 0,179"],
              ["Fichier de données désaligné", "Les symboles de gènes ne correspondaient pas aux valeurs. CXCL9 : 2,21 dans le panel de référence, 141 dans l'export R, 0 dans le fichier suspect.", "Tout relancé sur la source officielle"],
              ["Absence de comparateur clinique", "Aucune comparaison avec TMB et PD-L1, les biomarqueurs de routine.", "Résultat défavorable, conservé"]];
corr.forEach((c, i) => {
  const x = 0.72 + i * 4.05;
  s.addShape("roundRect", {x, y: 2.8, w: 3.75, h: 2.9, rectRadius: 0.06,
    fill: {color: i === 1 ? BLUSH : MIST}, line: {type: "none"}});
  s.addShape("rect", {x, y: 2.8, w: 0.05, h: 2.9, fill: {color: ORCHID}, line: {type: "none"}});
  s.addText(String(i + 1), {x: x + 0.25, y: 3.0, w: 0.5, h: 0.4, fontFace: F, fontSize: 16,
    bold: true, color: ORCHID});
  s.addText(c[0], {x: x + 0.25, y: 3.42, w: 3.3, h: 0.55, fontFace: F, fontSize: 14,
    bold: true, color: PLUM});
  s.addText(c[1], {x: x + 0.25, y: 4.0, w: 3.3, h: 1.2, fontFace: F, fontSize: 11.5, color: INK});
  s.addText(c[2].toUpperCase(), {x: x + 0.25, y: 5.2, w: 3.3, h: 0.35, fontFace: F,
    fontSize: 10, bold: true, color: ORCHID, charSpacing: 1.2});
});
note(s, "Quatre chiffres spectaculaires sont tombés en conséquence : +0,305, +0,103, une AUC interne de 0,789 et un gain TabPFN de +0,191.", 6.1);

// ================================================== 14. LIMITES
s = slide("14", "Ce qu'on ne peut pas conclure");
titre(s, [["Les limites, ", false], ["dites avant qu'on\nnous les dise.", true]], 1.05, 27);
puces(s, [
  {t: "Aucun gain démontrable sur le cancer d'entraînement, et deux biomarqueurs de routine — TMB et PD-L1 — font aussi bien que le modèle guidé (0,728 contre 0,701).", b: true},
  {t: "Le prior n'aide pas davantage quand les données sont rares : l'écart croît avec la taille d'échantillon, de +0,028 à cinquante patients à +0,164 à deux cent trente-huit."},
  {t: "Une cohorte, Riaz, contredit l'hypothèse sur cinq modèles sur sept. L'explication par le prétraitement anti-CTLA-4 est réfutée. L'anomalie reste ouverte."},
  {t: "Hétérogénéité inter-cohortes élevée : l'effet poolé masque une dispersion réelle et ne doit jamais être présenté seul."},
  {t: "Quatre cohortes sur six partagent le même pipeline d'annotation : confondant partiel."},
  {t: "Les analyses de la seconde moitié ont été formulées après avoir vu les premiers résultats. Elles génèrent des hypothèses, elles ne les confirment pas."},
], {x: 0.72, y: 2.75, w: 11.9, h: 4.0, fs: 13.5});

// ================================================== 15. MESSAGE FINAL
s = slide("15", "Message à retenir");
dots(s, 12.3, 6.4, 1.5, 55, BLUSH, 55);
titre(s, [["Restreindre aide. Restreindre\navec de la ", false], ["biologie", true], [" aide plus.", false]], 1.05, 27);
const fin = [["Dans le domaine", "gain non démontrable", GREY, MIST],
             ["Hors du domaine", "gain net et contrôlé", ORCHID, BLUSH],
             ["Stabilité", "multipliée par neuf", ORCHID, BLUSH],
             ["Où l'injecter", "variables, et prior de poids", "3E7C8A", "EDF6F8"]];
fin.forEach((f, i) => {
  const x = 0.72 + i * 3.05;
  s.addShape("roundRect", {x, y: 3.55, w: 2.8, h: 1.75, rectRadius: 0.06,
    fill: {color: f[3]}, line: {type: "none"}});
  s.addText(f[0].toUpperCase(), {x: x + 0.22, y: 3.78, w: 2.4, h: 0.3, fontFace: F,
    fontSize: 10.5, bold: true, color: f[2], charSpacing: 1.5});
  s.addText(f[1], {x: x + 0.22, y: 4.15, w: 2.4, h: 0.9, fontFace: F, fontSize: 14,
    bold: true, color: PLUM});
});
s.addShape("roundRect", {x: 0.72, y: 5.65, w: 11.9, h: 0.95, rectRadius: 0.05,
  fill: {color: MIST}, line: {type: "none"}});
s.addText([{text: "Le corollaire : ", options: {bold: true, color: ORCHID, fontFace: F, fontSize: 14}},
  {text: "la sélection statistique ne transfère pas — AUC externe proche du hasard, même sur une cohorte du même cancer. Les gènes retenus sont enrichis en fonctions de prolifération, ce qui suggère un raccourci propre à la cohorte.",
   options: {color: INK, fontFace: F, fontSize: 14}}],
  {x: 1.0, y: 5.85, w: 11.4, h: 0.6});

// ================================================== 16. MERCI
s = p.addSlide();
s.background = {color: IVORY};
dots(s, 2.0, 5.8, 2.2, 90, BLUSH, 60);
dots(s, 11.4, 1.8, 2.0, 70, ORCHID, 80);
s.addText("Merci.", {x: 0.72, y: 2.9, w: 8, h: 1.0, fontFace: F, fontSize: 44, bold: true, color: PLUM});
s.addShape("rect", {x: 0.72, y: 4.05, w: 1.5, h: 0.045, fill: {color: ORCHID}, line: {type: "none"}});
s.addText("Onze scripts régénèrent l'intégralité des résultats depuis les données brutes.\nMASTER_RESULTS.csv recense les 76 expériences avec leur statut, leurs intervalles et leurs graines.",
  {x: 0.72, y: 4.35, w: 8.6, h: 0.9, fontFace: F, fontSize: 13.5, color: INK, lineSpacingMultiple: 1.2});
s.addText("Habiba Djigo  ·  AIVANCITY  ·  2026", {x: 0.72, y: 6.3, w: 8, h: 0.35,
  fontFace: F, fontSize: 12.5, color: GREY});

p.writeFile({fileName: "Soutenance_KGML.pptx"}).then(() => console.log("deck OK"));
