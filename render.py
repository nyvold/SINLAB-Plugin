"""Re-render a pick after editing its knobs by hand.
Usage: python render.py picks/guitar/warm.json   ->  picks/guitar/warm_edited.wav"""
import sys, json
import text2fx.core as core
from common import LUFS, load_clip, channel, from_knobs, eq_curve, band_table

path = sys.argv[1]
d = json.load(open(path))
ch = channel()
setting = from_knobs(ch, d['knobs'])
core.export_sig(ch(load_clip(d['clip']), setting).normalize(LUFS), path.replace('.json', '_edited.wav'))
print('   20-250  250-1k   1k-4k   4k-8k  8k-20k')
print('  ' + '  '.join(f'{v:+6.1f}' for v in band_table(eq_curve(ch, setting)[0])))
print('written to', path.replace('.json', '_edited.wav'))
