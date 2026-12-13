# Improve SO-101 reliability at the grasp

**Start with the final approach and first lift.** In the original SO-101 experiment, 13 of 18 failures involved contact with both jaws but insufficient lift, three lacked simultaneous contact, and two lost the cube during transfer ([trial log](../runs.csv)). The labels identify the first missed criterion. Several mechanisms can produce the same label, including a shallow grasp, mistimed closure or insufficient commanded height. The baseline sees measured joints, initial cube coordinates and a clock, so more camera pixels cannot change its behavior ([training code](../train.py)). Compare control changes on the same starts, test image resolution separately, then validate the selected policy on fresh positions.

## A 2 mm shortfall can hide a successful placement

The 50-demo policy in case 35 reached **42.8 mm** against a 45 mm height requirement and finished only 8.6 mm from target center. Retain the original verdict, but plot peak height alongside placement error to separate near misses from drops ([scores](../runs.csv), [success rule](../sim.py)). For each development failure, replay the expert from the same start. Measure gripper alignment in millimeters just before closure, the duration of continuous two-jaw contact, and cube displacement relative to the gripper during lift. Compare requested and measured jaw angles.

An offset before closure motivates a better approach trajectory. Good alignment followed by slipping just as the arm rises motivates testing a brief closed-jaw pause in the demonstrations. For losses during transport, compare a smoother transfer against the same grasp. Change one teacher behavior at a time and keep contact physics and scoring fixed. These are diagnostic proposals, independent of the measured baseline outcomes.

## Chunk length changes when ACT can correct errors

At 20 Hz, executing all **5, 10 or 22** predicted actions gives **0.25, 0.50 or 1.10 seconds** between observations. Each divides the 110-step trajectory evenly. The expert closes the jaw at steps 26–32 and starts lifting at step 33, counting from zero. A 22-step chunk beginning at step 22 commits to both phases before observing the outcome. The 5-step version can query again at steps 30 and 35 ([script](../sim.py)). The original ACT study found that longer predictions helped up to a point on its tasks. Its optimum cannot be transferred directly to this arm ([Zhao et al., Fig. 8](https://arxiv.org/pdf/2304.13705)).

Changing both prediction length and execution length tests the combined controller. To separate them, train on overlapping windows starting every frame and mask padding at episode ends. Hold prediction length at ten and execute ten, five or one command before replanning. At one command, compare temporal ensembling against the latest prediction alone. LeRobot can blend forecasts for the same action time to smooth abrupt changes, at the cost of retaining older forecasts ([implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py)). Faster queries still cannot reveal a displaced cube from its initial position alone.

## Coverage and timing make different predictions

**Case 34 failed at every demo count**, even though a training start was 3.22 mm away ([training starts](../data.npz), [trials](../runs.csv)). Compare 25 random starts, a 5 × 5 grid spanning the corners and a sample weighted toward the edges. Keep optimization budgets and test starts paired. Broader manipulation studies support studying diversity separately from repetition, although their results cover more varied tasks and objects ([data scaling study](https://arxiv.org/abs/2410.18647)).

A separate intervention exploits the synchronized script. At each timestep, subtract the training demonstrations’ mean command and divide by their per-joint standard deviation with a small floor. ACT then predicts deviations from that typical motion. Compare this against global normalization using the same demos. A gain would show that synchronized timing helps on this task. Test variable starts or pauses separately before relying on that timing assumption. For genuine recovery, collect expert corrections from realistic wrist deviations and provide current object observations so ACT can detect slips ([DART](https://arxiv.org/abs/1703.09327), [DAgger](https://proceedings.mlr.press/v15/ross11a.html)).

## More pixels help only when the cube is visible

Compare **32 × 32 and 128 × 128** views by downsampling the same overhead render. Match the field of view, actions and training seeds. With a red-pixel centroid feeding ACT alongside measured joints, report detection misses, localization error before contact and success under changed lighting. This tests engineered RGB perception. The original ACT approach learns spatial image features through ResNet-18 and poses a separate question about representation learning ([ACT architecture](https://arxiv.org/pdf/2304.13705)).

If the wrist obscures the cube, inspect a complementary camera angle before increasing resolution. Prior grasping research found that wrist and external views can compensate for limited visibility ([Seeing the World through Your Hands](https://jiajunwu.com/papers/seehand_iclr.pdf)). A useful check is to replace live images with a constant frame at inference and measure the loss of success across varied starts.

## Conclusion

Treat the original 40 starts as development cases. Freeze the selected checkpoint and sampling rule before the final evaluation. Report paired gains and regressions, separate results by training seed and region, and count first attempts separately from retries. The original balanced evaluation gives the edge half the weight even though it covers 36% of the rectangle ([sampling code](../sim.py)).

For a fixed policy tested once on a prespecified number of independent, identically distributed starts, zero failures gives a one-sided 95% exact lower bound of 0.05 raised to the power 1/n. **40/40 gives 92.8%, while 299/299 gives 99.0%** ([NIST exact binomial limits](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)). For fixed counts by region, report bounds separately per region. Replaying identical positions across seeds measures training variability. A claim about real hardware would require separate testing across physical conditions.
