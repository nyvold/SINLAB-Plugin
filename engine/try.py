"""Query the pool with any words.
Usage: python try.py underwater gloomy --clip guitar
For each word: find the pool setting whose change to the clip points most in the word's direction, apply it.
"""
import argparse, json, time
import text2fx.core as core
from common import (LUFS, DEMO, load_clip, channel, load_clap, load_pool, unit, text_directions,
                    eq_curve, band_table, knobs, socialeq, corr)


def query_vectors(clap, words, text_mean, dry, emb):
    """word_directions: one per word, (words, 512). setting_changes: one per setting for this clip, (settings, 512)."""
    word_directions = text_directions(clap, words, text_mean)   # "this sound is X" minus the average SocialEQ word
    setting_changes = unit(emb - dry)                           # what each setting changed: processed minus dry
    return word_directions, setting_changes


def search(word_directions, setting_changes):
    """Exhaustive cosine search: score every setting, keep the best per word. Returns one setting index per word."""
    scores = word_directions @ setting_changes.T   # dot product of every word with every setting: (words, settings)
    return scores.argmax(1)                        # unit vectors, so dot product = cosine similarity


def write_result(eq, sig, clip, word, setting):
    """Render the picked setting on the clip and save audio + editable knobs to demo/<word>/."""
    core.export_sig(sig.clone().normalize(LUFS), f'{DEMO}/{word}/original.wav')
    core.export_sig(eq(sig, setting[None]).normalize(LUFS), f'{DEMO}/{word}/retrieval.wav')
    json.dump({'clip': clip, 'word': word, 'knobs': knobs(eq, setting)},
              open(f'{DEMO}/{word}/retrieval.json', 'w'), indent=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('words', nargs='+')
    ap.add_argument('--clip', required=True)
    a = ap.parse_args()

    settings, clips, dry, emb, text_mean = load_pool()
    c = clips.index(a.clip)
    clap = load_clap()
    eq = channel()
    seq = socialeq()

    t0 = time.time()
    word_directions, setting_changes = query_vectors(clap, a.words, text_mean, dry[c], emb[c])
    k = search(word_directions, setting_changes)
    print(f'query: {(time.time()-t0)*1000:.0f} ms for {len(a.words)} words (text embedding + search)\n')

    sig = load_clip(a.clip)
    curves = eq_curve(eq, settings[k])
    print(f'{"word":>10}  {"setting":>8}   20-250  250-1k   1k-4k   4k-8k  8k-20k   r(SocialEQ)')
    for j, w in enumerate(a.words):
        write_result(eq, sig, a.clip, w, settings[k[j]])
        r = f'{corr(curves[j], seq[w][0]):+.2f}' if w in seq else '   -'
        print(f'{w:>10}  {int(k[j]):>8}  ' + '  '.join(f'{v:+6.1f}' for v in band_table(curves[j])) + f'   {r:>6}')
    print(f'\nwritten to {DEMO}/<word>/  e.g.  afplay "{DEMO}/{a.words[0]}/retrieval.wav"')
