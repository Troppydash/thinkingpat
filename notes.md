## Equity groups
https://www.desmos.com/calculator/z9bo4weu63

## Engines
11_01
- groups: 10, 10, 8, 8
- 2GB mem
- exploitability /shrug
- at 7.2m iters, 0.15 ish ev against equity

11_03
- groups: 20, 30, 30, 10
- 6GB mem
- mc_cfr, T scaled average
- 90m iters, around 30m-1h
- exploitability 3.49986 sb
- 0.30985 +- 0.07289 against equity

11_04
- same as 11_03
- iteration decay scaling
- 260m iters, around 1h
- exploitability -0.7
- 0.3281935483870922 +- 0.06252646680024185 against equity


11_05 (v2)
- 40, 200, 200, 100
- last 2 groups only
- 1.14b iters, around 7 hours
- response_strength -1.64795 +- 0.03866 sb
- 0.2606799999999989 +- 0.08007364903902123 against equity
- 0.05345956873315552 +- 0.02294816761648628 against 11_04


11_15 (v3)
- preflop V5: 169
- flop V5: 169 600 = 120k
- turn V5: 10 20 600 = 120k
- river V5: 5 10 20 200 = 300k
- engine V5
- mem 16GB
- info arena gap ./builds/2/thinkingpat ./builds/3/thinkingpat diff +0.0271 +- 0.0153 sb (worse)

11_30 (v4)
- preflop V5: 169
- flop V6: 50 2000 = 100k
- turn V6: 1 40 3000 = 120k
- river V6: 1 10 40 500 = 200k
- engine V6
- mem 11GB
- 1'944'000'000 iters. still improving
- strategy
    - dcfr
    - purity eval
- perf
    - fixed point infoset + regret matching/sample
    - reuse board
    - group indexed layout
    - prefetching + lookahead prefetching 
    - equity bot via texture
    - saving via bitmask and zstd level 1
    - suit index caching for to_cached per board
    - choose speedup via memo
    - betting tree size + outcome
    - bits speedup on arm
- M4: 350'000 iter/s