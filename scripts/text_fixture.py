"""Expected chunking for the Rust text tests. Run where pocket-tts 4.0.1 is installed."""
import json, pathlib
from pocket_tts.models.text_chunking import split_into_best_sentences, prepare_text_prompt
from pocket_tts.modules.text_conditioner import JsonTokenizer
ROOT = pathlib.Path(__file__).resolve().parents[1]
t = JsonTokenizer(4000, str(ROOT / "models/english/tokenizer.json"))
R = {"’": "'", "‘": "'"}
T = ["Hello, world.", "hello", "  two   spaces\nand a line ", "wait -", "she said \"hi\"", "(what?) , ok; fine:", "It draws 4.1 kW. Not 5.25 kW! Right?... Yes.",
 "Close the window before the storm arrives. I can hear the thunder rolling in from the next valley.",
 "The battery is holding at four point one kilowatts, nothing has tripped, and the house is warm, so relax.",
 "I’m here, ‘love’… , and you’re not", "éclair time", "3 cats", "...", "?!", "\"", "a, b, c", "One. Two. Three. Four. Five. Six.",
 "When the rain finally stopped, the whole street smelled of wet dust and eucalyptus, and the neighbour's dog, who had been barking since four, lay down on the warm concrete, sighed like an old man, and slept; meanwhile the kettle clicked off, the radio muttered about cricket, and nobody moved.",
 "First sentence here is short. " * 12, "no punctuation just a very long run of words that keeps going " * 6]
out = [{"text": x, "chunks": [[*prepare_text_prompt(c, False, False, True, True, R)] for c in split_into_best_sentences(t, x, 50, False, False, True, True, R)]} for x in T]
for o in out:
    for c in o["chunks"]: c[1] += 2; c.append(t.encode(c[0]))
json.dump(out, open(ROOT / "tests/text_fixture.json", "w"), ensure_ascii=False, indent=0); print(len(out))
