# Online selector comparison

Eight diagnostic development episodes, `online_eval[0:30]`. Replan 20, visual top-50, raw prior, memory weight 0.5, calibrated exponent, horizon 50, 10 flow steps. S0, direction, and the unsteered baseline are the published runs on these same episode ids. New selectors use the seed with the best validation recall.

- direction: 57.9% versus unsteered 50.4% on 240 episodes. Gain 7.5% (episode bootstrap 2.5% to 12.5%). Rescued 30, lost 12, McNemar p=0.008. Tasks improved/unchanged/degraded 4/3/1.
- S0: 54.2% versus unsteered 50.4% on 240 episodes. Gain 3.8% (episode bootstrap -1.3% to 9.2%). Rescued 26, lost 17, McNemar p=0.222. Tasks improved/unchanged/degraded 3/3/2.
- S1: 53.8% versus unsteered 50.4% on 240 episodes. Gain 3.3% (episode bootstrap -1.7% to 8.3%). Rescued 27, lost 19, McNemar p=0.302. Tasks improved/unchanged/degraded 4/2/2.
- S2: 52.5% versus unsteered 50.4% on 240 episodes. Gain 2.1% (episode bootstrap -3.3% to 7.5%). Rescued 26, lost 21, McNemar p=0.560. Tasks improved/unchanged/degraded 3/2/3.
- S2H: 46.7% versus unsteered 50.4% on 240 episodes. Gain -3.7% (episode bootstrap -8.8% to 1.3%). Rescued 19, lost 28, McNemar p=0.243. Tasks improved/unchanged/degraded 3/1/4.
- S3: 53.3% versus unsteered 50.4% on 240 episodes. Gain 2.9% (episode bootstrap -2.5% to 8.3%). Rescued 26, lost 19, McNemar p=0.371. Tasks improved/unchanged/degraded 3/2/3.
