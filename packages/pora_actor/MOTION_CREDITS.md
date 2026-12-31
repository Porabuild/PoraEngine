# Where the movements come from

`motion_data.blood` was made from these recordings with `pora cook-motion`.

**A game that uses `pora_actor` must show this line, for example in its credits or on its web page (CC BY 4.0 asks for it):**

> Motion data: 100STYLE Dataset by Ian Mason, Sebastian Starke and Taku Komura (https://doi.org/10.1145/3522618), CC BY 4.0, changed. Universal Animation Library by Quaternius, CC0.

| Source | Used | Licence | From | SHA-256 |
|---|---|---|---|---|
| 100STYLE Dataset, Ian Mason, Sebastian Starke, Taku Komura | walking and running of the free, zombie and heavy styles: takes Neutral_TR1, Zombie_TR1, Heavyset_ID, Heavyset_TR1 | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ | https://zenodo.org/record/8127870 | |
| Universal Animation Library, Standard, Quaternius | moves and idles | CC0 1.0 | https://opengameart.org/content/universal-animation-library | `18ff1a7215f4852b320203e8aaf02a1578b5c8eef9027fbaedfcedc7b85a3ac2` |
| Universal Animation Library 2, Standard, Quaternius | moves | CC0 1.0 | https://opengameart.org/content/universal-animation-library-2 | `ec0e40d6d78fe9aaad59e322f40865a8675c22f0745e291622e54520391a9217` |

What was changed: moved to the engine's own skeleton of 22 joints, cut into clips, resampled to 30 frames a second, stored as whole numbers.
