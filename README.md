# OVO

OVO is a warehouse simulator for autonomous forklifts. Run the same shift twice, change how the fleet picks jobs or routes around traffic, and count how many orders make it out the door.

![Three loaded forklifts passing each other between the racks and the shipping docks](docs/media/traffic.webp)

The Rust engine advances in 50 ms steps. It tracks each truck’s steering, braking, fork height, load and battery. If a truck blocks an aisle, you can rewind the shift and see who was waiting for whom.

## Run the shift

You’ll need stable Rust and Node.js 22.12+ with npm. The [trained models](models/) are included. Run these commands from the repository root.

~~~sh
npm ci --prefix web
npm run build --prefix web
cargo run --release -p ovo-server -- \
  serve --shift-plan examples/peak-shift.json
~~~

Open [127.0.0.1:8787](http://127.0.0.1:8787). The [64-truck shift](examples/peak-shift.json) starts paused. Choose **Full RL** under **Control** to use the models in the clips, then press **Run**. Try **8×** for the first minute. Click a truck to see its route and lidar readings.

## Follow pallet 1744

<p>
  <img src="docs/media/pickup.webp" width="49%" alt="Forklift 006 lines up with a pallet at IN-02, slides its forks underneath and reverses with the load">
  <img src="docs/media/putaway.webp" width="49%" alt="Forklift 006 turns in the aisle, raises the same pallet to the top shelf, sets it down and withdraws its forks">
</p>

About 80 seconds into the shift, forklift **006** picks up the pallet at dock **IN-02**. After another 53 seconds, it sets the load on the top shelf, **4.5 m** above the floor. The clips show the pickup at 2× speed and the lift at 5×.

## How the fleet makes decisions

The **dispatcher** chooses a job, the **slotter** picks a storage location, the **router** finds a path and the **pilot** steers the truck. You can switch each one from hand-written rules to a trained model independently.

Consider two jobs. One pickup is 15 m farther away but has one extra point of priority. All else equal, the [default dispatcher](crates/ovo-sim/src/wms.rs) gives the farther job a five-point lead.

$$
S = 20P + 35U - d - \frac{L}{4} - 12C
$$

Higher scores win. $P$ is priority, $U$ rises as the deadline approaches, and $C$ measures congestion in the destination aisle. The two distances are straight-line estimates in meters, $d$ to the pickup and $L$ from pickup to drop-off.

The [trained dispatcher](models/dispatcher.json) adds $25\tanh(w^\top x + b)$ to each score. Its 16 inputs include battery charge, traffic at the pickup and how far away the other jobs are. The model can add or subtract at most 25 points per job. It can reverse that five-point decision, but it can’t overturn a lead of more than 50.

The [router](crates/ovo-sim/src/traffic.rs) checks when a lane will be free and can penalize routes with upcoming reservations. The [pilot](crates/ovo-sim/src/nn.rs) uses 32 simulated lidar rays and the truck’s state to adjust speed and steering. A separate [safety check](crates/ovo-sim/src/shield.rs) looks ahead and can brake before a collision.

<details>
<summary>How the models learn</summary>

The [driving trainer](training/train_pilot.py) starts by copying an expert controller. Then it lets the learner drive and asks the expert what to do in the situations the learner gets itself into. This is called DAgger. [PPO fine-tuning](training/finetune_ppo.py) can then adjust the pilot using rewards from simulated maneuvers.

The [fleet trainer](training/train_macro.py) evaluates dispatch, storage and routing over whole shifts. In its evolution strategy, it nudges the weights in opposite directions and tests both versions on the same orders. Completing more jobs helps. Late orders, waiting, deadlocks, safety interventions and collisions all lower the score in the physical simulation.

</details>

## Which models helped?

The [30 test runs](docs/shift-results.csv) cover three fleet sizes, five policies and two random seeds. For each seed, every policy saw the same [15 minutes of orders](examples/waves.json) and had five more minutes to finish work. The chart shows **average orders shipped out of 24**. A pallet still waiting at the dock doesn’t count.

![Mean orders shipped with 20, 40 and 60 forklifts. All four models led with 20 trucks. The router alone led with 40 and 60.](docs/media/orders.svg)

With 60 trucks, changing only the router raised the average from **14 to 19.5**. With 20 trucks, all four models together did best. These results cover just two order schedules.

To repeat the [comparison](examples/full-ai-experiment.json) without the viewer, use Python 3 and the release build.

~~~sh
cargo build --release -p ovo-server
python3 training/experiment.py \
  examples/full-ai-experiment.json \
  --out training/runs/readme --jobs 3
~~~

Open `training/runs/readme/report.html` for the charts. The [experiment runner](training/experiment.py) also writes `runs.csv` and checks that every run with the same seed received the same orders.
