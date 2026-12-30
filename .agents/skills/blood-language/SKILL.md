---
name: blood-language
description: Write, test and debug Blood (.blood) code. Read before writing or reviewing any Blood, because it is a new language that models know little about and habits from Rust, Swift, Go or TypeScript produce code that does not compile.
---

# Blood in one page

Pinned toolchain: 0.0.28 (`workspace.blood`). The compiler ships its own manual: `blood guide` (overview), `blood guide std` (library signatures), `blood guide language|ownership|effects|testing|perf|traps`. Look things up there instead of guessing. `blood show std.sys.Fs --sig` prints any API.

## Work loop

1. `blood check --all-errors` after every edit (well under a second).
2. `blood test PACKAGE -k "part of test name" --guard` while iterating.
3. `blood lint` must report `ok: 0 lint findings`.

**Read the counts, not just the first word.** `blood check PACKAGE` can print `ok` while a test block has errors. A test that did not compile is listed as `unprepared` and `refused`, and it did **not** run. You want `executed` equal to `picked`, `failed=0` and `refused=0`. Fuzz tests are the exception: they need `blood test --tag vm_fuzz --engine vm --fuzz 40`.

## New since 0.0.25

- List every package whose names you use in `deps`, also those that only a `@derive` uses (`abi`). Otherwise: `undeclared_dep`.
- `cannot_mutate_immutable_borrow` on a value of a type parameter `G` means the bound is missing: write `G: ... + std.Storable`.
- `{ LIMIT }` in a pattern always makes a new variable `LIMIT`. To compare with a constant write `{ LIMIT: LIMIT }`.
- A host built with `--export-rt` and its reloaded library must come from the same compiler version.
- After a trap a WASM instance is dead. Make a new one, do not call into it again.

## The basics, compiled

```blood
namespace skill_examples.basics

@derive(Copy, Eq, Show)
pub enum Phase { Idle, Windup { left_s: f32 }, Strike }

pub struct Fighter {
    pub name: str
    pub hp: f32
    pub phase: Phase
    pub hits: Vec<u32>
}

// Constructors and methods are plain functions named `Type.name`
pub fn Fighter.new(name: str) -> Fighter {
    Fighter { name: name.clone(), hp: 100.0f32, phase: .Idle, hits: Vec.new<u32>() }
}

// `mut` = may change it, `move` = takes ownership, neither = read only
pub fn Fighter.step(mut f: Fighter, dt: f32) {
    f.phase = match f.phase {
        .Idle => Phase.Idle
        .Windup { left_s } => if left_s <= dt { Phase.Strike } else { Phase.Windup { left_s: left_s - dt } }
        .Strike => Phase.Idle
    }
}

test "windup turns into a strike" {
    let f = Fighter.new("ash")        // `let` is already mutable; there is no `let mut`
    f.phase = .Windup { left_s: 0.03f32 }
    f.step(0.02f32)                   // a method receiver needs no `mut` at the call
    assert f.phase is .Windup { .. }
    f.step(0.02f32)
    assert f.phase == .Strike
    f.hits.push(7u32)
    assert f.hits.len() == 1u64       // lengths are u64 and need `()`
}
```

## Failures and outside services

```blood
namespace skill_examples.effects

@derive(Copy, Show)
pub struct BadLevel { line: u64 }

// `needs` = outside services used, `fails` = errors raised. Return type comes first.
pub fn count_tiles(path: str) -> u64 needs { std.sys.Fs } fails { std.sys.IoError, std.Malformed, BadLevel } {
    let text = std.sys.Fs.read_text(path)?
    let n: u64 = 0u64
    for i in 0u64..text.len() {
        let ch = text.byte(i)
        if ch == '#' { n += 1u64 }                    // byte literals are '#', not b'#'
        else if ch != '.' && ch != '\n' { fail BadLevel { line: 0u64 } }
    }
    n
}

test "tiles are counted and errors are values" {
    provide { std.sys.MemFs } {                       // files stay in memory
        std.sys.write_text("a.txt", "##.\n#..")?
        assert count_tiles("a.txt")? == 3u64
        let got: Option<u64> = try count_tiles("missing.txt")   // several error types: drop to Option
        assert got is .None
        assert (count_tiles("missing.txt") ?? 0u64) == 0u64
    }
}
```

## Things that trip agents up

| You wrote | Blood wants |
|---|---|
| `let mut x`, `import`, `;`, `a::b`, `x as u32`, `/* */` | `let x`, full dotted path, nothing, `a.b`, `x.to_u32()`, `//` |
| `1.0`, `0` in typed maths | `1.0f32`, `0u64`. Suffix whenever it says `untyped_literal` |
| `Some(x)`, `Ok(x)`, `None` | `.Some(x)`, `.Ok(x)`, `.None` |
| `"$user.name"` | `"${user.name}"` (`$$` for a dollar sign) |
| `a + b` for strings | `"$a$b"` or `s.push(b)` |
| closure saved in a variable or field | pass it straight into the call: `xs.filter { x => x > 2 }`. For stored behaviour use an enum plus `match` |
| `v.remove(i)` alone | it can fail: `(try v.remove(i)).is_ok()`, or `v.remove(i) ?? other` for the value. `let _ = try ...` is a lint finding |
| `(try f()).is_err()` when `f` has several error types | `let r: Option<T> = try f()`, or `try { f()? } catch { .. }`. `Result` needs exactly one |
| `v.get(i)`, `map.get(k)` in hot code | they copy. Use `v[i]`, `v.get_view(i)`, `map.get_view(k)` |
| `std.test.TempDir` | `std.r#test.TempDir`. It is linear: end with `.close(move t)` or `.keep(move t)` |
| passing a struct you will change | `f(mut s)` at the call when it is not the receiver |

Runtime traps end the process: integer overflow, out-of-range index, slicing a `str` inside a character, division by zero. For data from files or the network, check sizes **before** doing arithmetic on them.

## Rules for engine code

- No heap allocation per frame or tick. Reuse buffers with `.clear()`. Prove it with `@budget(max_heap_allocs: 0)` on a test wrapper, never on a small hot function (it stops inlining).
- Simulation code is deterministic: fixed time step, seeded randomness, no clock, no `Map` with outside keys.
- Code mirrored in C (`packages/pora_jobs/c/pora_jobs.c`) must change in the same edit. `blood test pora_jobs` compares the results bit by bit.
- Every fix starts with a test you have watched fail.

Every `blood` block here is compiled and run by `node scripts/test_skills.mjs`. When you learn a new trap, add it here with a working example.
