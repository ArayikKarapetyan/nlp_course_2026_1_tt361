# GloVe: 10 vs 50 epochs

## 10 epochs

- Mean cosine of random word pairs: 0.557
- similarity(unteachable, teacher) = -0.905
- similarity(recomputation, computation) = 0.864
- similarity(unnaturalness, natural) = -0.934
- teaching: musical (0.99), ends (0.99), management (0.99), western (0.99), scientific (0.99)
- computation: maria (0.99), claude (0.99), predicting (0.99), glamor (0.99), sore (0.99)
- man: born (0.99), very (0.99), time (0.99), good (0.99), who (0.99)
- church: college (1.00), pressure (0.99), between (0.99), party (0.99), war (0.99)
- money: love (1.00), without (0.99), your (0.99), claim (0.99), working (0.99)
- teacher : teaching = computer : **postwar** (expected computing; top 5: postwar, sheer, cousins, brick, pupil)
- natural : naturally = quick : **suddenly** (expected quickly; top 5: suddenly, gradually, helped, he, morgan)

## 50 epochs

- Mean cosine of random word pairs: 0.380
- similarity(unteachable, teacher) = -0.528
- similarity(recomputation, computation) = 0.042
- similarity(unnaturalness, natural) = -0.306
- teaching: christian (0.82), handling (0.81), greek (0.79), scientific (0.78), research (0.78)
- computation: polo (0.93), arcade (0.92), blitz (0.91), bordering (0.91), babylonians (0.91)
- man: woman (0.93), girl (0.91), boy (0.89), young (0.86), who (0.86)
- church: state (0.84), program (0.84), performance (0.82), class (0.81), economy (0.81)
- money: attention (0.81), make (0.81), desire (0.79), without (0.79), pay (0.77)
- teacher : teaching = computer : **drexel** (expected computing; top 5: drexel, disarmed, bogus, tribune, lo)
- natural : naturally = quick : **occasionally** (expected quickly; top 5: occasionally, trot, fastened, ordain, snowed)
