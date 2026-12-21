"""Crée une version française des légendes MSR-VTT (traduction automatique EN→FR)
pour évaluer les requêtes en français.

Usage : python make_french_queries.py data/msrvtt_test_1k.json results/queries_fr.json
"""
import json
import sys

from videosearch.translate import translate

ann = json.load(open(sys.argv[1], encoding="utf-8"))
fr = translate([x["caption"] for x in ann], src="en", tgt="fr")
json.dump(fr, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
for en, f in list(zip([x["caption"] for x in ann], fr))[:5]:
    print(f"{en}  ->  {f}")
