# Example games

Two finished games, each made by an AI agent from an empty `pora new` project and one paragraph of text. All art, levels, sounds and music are code.

| Game | What it shows |
|---|---|
| [`acorn-moon`](acorn-moon) | Pixel art platformer: 3 levels, double jump, rafts, foes, lanterns to come back to, title and end screens |
| [`dead-orbit`](dead-orbit) | First person shooter: key card and doors, a rifle, a scatter gun and fists, two kinds of robots, barrels, a reactor to destroy |

Start your own game from one of them:

```bash
out/pora new ../my_game --kind acorn-moon    # or dead-orbit
cd ../my_game
blood test game --guard
blood build game.main --dev -o out/game
./out/game play
```

`win.txt` holds the keys of a whole game from start to win: `./out/game run --script "$(cat game/win.txt)"`. `scripts/test_new_game.mjs` plays it on the Mac and in the browser, and both must end in the same place.
