# OVO

## Abstract

OVO simulates autonomous forklifts sharing a warehouse. We ran 30 shifts to see how dispatch, storage, routing and driving decisions affect the number of orders shipped. With 20 trucks, the fleet shipped the most orders on average when all four models were enabled. With 40 or 60 trucks, enabling only the learned router worked best.

![A loaded forklift reverses into the junction as two empty trucks turn toward the docks. Another truck waits between the racks.](docs/media/traffic.webp)

The Rust engine advances in 50 ms steps. It tracks each truck’s steering, braking, fork height, load and battery. If a truck blocks an aisle, you can rewind the shift and see who was waiting for whom.

## Run the shift

You’ll need stable Rust and Node.js 22.12+ with npm. The [trained models](models/) are included. Run these commands from the repository root.

~~~sh
npm ci --prefix web
npm run build --prefix web
cargo run --release -p ovo-server -- \
  serve --shift-plan examples/peak-shift.json
~~~

Open [127.0.0.1:8787](http://127.0.0.1:8787). The [64-truck shift](examples/peak-shift.json) starts paused. Choose **Full RL** under **Control** to load all four models before pressing **Run**. Try **8×** for the first minute.

![Overhead view of forklifts carrying pallets through two cross aisles, turning into rack aisles and waiting for traffic](docs/media/fleet.webp)

About five minutes in, **014** comes down the center aisle with a load and turns toward the right side of the screen. On the left, **010** picks up a pallet at IN-02. The clip runs at 5× speed.

## Follow pallet 1745

<p>
  <img src="docs/media/pickup.webp" width="49%" alt="Forklift 006 lines up with a pallet at IN-03, slides its forks underneath and reverses with the load">
  <img src="docs/media/putaway.webp" width="49%" alt="Forklift 006 turns in the aisle, raises the same pallet to the top shelf, sets it down and withdraws its forks">
</p>

Forklift **006** picks up the pallet at **IN-03** about 2½ minutes into the shift. Just over two minutes later, it places the load on the top shelf, **4.5 m** above the floor. The clips show the pickup at 2× speed and the lift at 5×.

## What the forklift sees

![Overhead view of forklift 016 scanning the bottom rack level. Red dots mark hits on pallets, rack posts and passing forklift 035.](docs/media/lidar-ground-level.webp)

This 2× replay hides the upper shelves so you can see the gaps between pallets. **Red dots mark where the rays hit.** Watch the dots move along the rack as **016** drives past, then trace **035** as it passes below.

Click a forklift in the [viewer](crates/ovo-server/src/lib.rs) to see its route in blue and the same [32 lidar rays](crates/ovo-sim/src/collision.rs) the [pilot](crates/ovo-sim/src/nn.rs) uses. Each ray travels up to **12 m** at **40 cm above the floor**. A low load blocks the truck’s forward view. Lift it above the scan and the rays pass underneath.

The [driving network](models/warehouse_pilot.json) takes 52 inputs $x$, including lidar readings, truck motion and target position. It predicts two corrections $f_\theta(x)$, one for speed and one for steering. The pilot scales them and adds them to the controller’s normalized command $u_0$.

$$
\hat u = \mathrm{clip}(u_0 + 0.55\cdot f_\theta(x), -1, 1)
$$

Each network output lies between −1 and 1, so it can change either command by at most 0.55 on that scale. The controller rejects proposals that reverse direction or steer too far from the original command. A separate [safety check](crates/ovo-sim/src/shield.rs) can still brake.

## How the fleet picks a job

The **dispatcher** assigns jobs, the **slotter** chooses storage locations and the [router](crates/ovo-sim/src/traffic.rs) plans around reserved lanes. Each can run with or without a learned model, independently of the pilot.

At [tick 11356](docs/dispatch-11356.csv), forklift **012** had two pallets to choose from at dock IN-05. The [default dispatcher](crates/ovo-sim/src/wms.rs) scores each job using this rule.

$$
S = 20P + 35U - d - \frac{L}{4} - 12C
$$

Higher scores win. $P$ is priority, $U$ rises as the deadline approaches, and $C$ measures congestion in the destination aisle. The distances $d$ (to pickup) and $L$ (pickup to drop-off) are straight-line estimates in meters.

The [trained dispatcher](models/dispatcher.json) adds $25\tanh(w^\top x + b)$ to each score. Its 16 inputs include battery charge, traffic at the pickup and the job’s distance relative to the other options. The correction stays within 25 points per job.

| | Job 9 | Job 36 |
| --- | ---: | ---: |
| To pickup | 24.5 m | 25.4 m |
| Loaded distance | 35.1 m | 27.0 m |
| Base score | 356.70 | **357.84** |
| With model | **356.45** | 351.52 |

Both jobs had the same priority and urgency. The shorter loaded trip gave job 36 a 1.15-point lead. The model subtracted 6.33 points from job 36 and just 0.25 from job 9, so job 9 won.

<details>
<summary>How the models learn and how a shift is scored</summary>

The [pilot](training/train_pilot.py) first copies an expert controller. Then it drives and learns from the expert’s corrections, a method called DAgger. [PPO fine-tuning](training/finetune_ppo.py) can further adjust the pilot using rewards from simulated maneuvers.

The [fleet trainer](training/train_macro.py) scores dispatch, storage and routing over a whole shift. In the physical simulation, each shipped order or pallet put away earns one point. If $`N`$ is their combined count, the score is

```math
\begin{aligned}
R &= N - 0.5T - W/600 - D/40 \\[2pt]
  &\quad - 2\ln(1 + H/20) - 50K
\end{aligned}
```

The penalties cover late orders $`T`$, combined seconds waiting in traffic $`W`$, deadlocks broken $`D`$, safety interventions $`H`$ and collisions $`K`$. Ten trucks waiting one minute each cost one point, cancelling the gain from one extra shipment.

The trainer tests two versions of the same model on identical orders. It adds a small random change to the weights in one version and subtracts it in the other. The difference in their ranks tells the trainer which direction to favor. This is an evolution strategy.

</details>

## Which models helped?

The [30 test runs](docs/shift-results.csv) cover three fleet sizes, five policies and two random seeds. For each seed, every policy saw the same [15 minutes of orders](examples/waves.json) and had five more minutes to finish work. The chart shows **average orders shipped out of 24**. A pallet still waiting at the dock doesn’t count.

![Mean orders shipped with 20, 40 and 60 forklifts. All four models led with 20 trucks. The router alone led with 40 and 60.](docs/media/orders.svg)

With 20 trucks, all four models together raised the average from **12 to 17.5**. With 60 trucks, the router alone raised it from **14 to 19.5**. All 30 runs finished without collisions. These results cover just two order schedules.

To repeat the [comparison](examples/full-ai-experiment.json) without the viewer, use Python 3 and the release build.

~~~sh
cargo build --release -p ovo-server
python3 training/experiment.py \
  examples/full-ai-experiment.json \
  --out training/runs/lidar-comparison --jobs 3
~~~

Open `training/runs/lidar-comparison/report.html` for the charts. The [experiment runner](training/experiment.py) also writes `runs.csv` and checks that every run with the same seed received the same orders.

## License

[MIT](LICENSE) © 2026 hlibstrochkovskyi
