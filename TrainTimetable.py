import csv
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from ortools.sat.python import cp_model


# 1. INFRASTRUCTURE & TRAIN DATA MODELS

@dataclass
class Station:
    id: str
    name: str
    platforms: int


@dataclass
class TrackSegment:
    from_station: str
    to_station: str
    travel_time: int
    is_single_track: bool
    headway: int


class RailwayNetwork:
    def __init__(self):
        self.stations: Dict[str, Station] = {}
        self.segments: Dict[Tuple[str, str], TrackSegment] = {}

    def add_station(self, station_id: str, name: str, platforms: int):
        self.stations[station_id] = Station(station_id, name, platforms)

    def add_segment(self, u: str, v: str, travel_time: int, is_single_track: bool = True, headway: int = 3):
        self.segments.pop((v, u), None)
        self.segments[(u, v)] = TrackSegment(u, v, travel_time, is_single_track, headway)
        if is_single_track:
            self.segments[(v, u)] = TrackSegment(v, u, travel_time, is_single_track, headway)
        else:
            # Double track: independent tracks in both directions
            self.segments[(v, u)] = TrackSegment(v, u, travel_time, is_single_track, headway)


@dataclass
class Train:
    id: str
    name: str
    route: List[str]
    earliest_departure: int    
    latest_departure: int
    min_dwell: int = 2
    max_dwell: int = 15
    speed_factor: float = 1.0
    priority: int = 1          

    def get_segments(self) -> List[Tuple[str, str]]:
        return [(self.route[i], self.route[i + 1]) for i in range(len(self.route) - 1)]


# 2. CP-SAT CSP SOLVER ENGINE

class TimetablingSolver:
    def __init__(self, network: RailwayNetwork, trains: List[Train], horizon: int = 1440):
        self.network = network
        self.trains = trains
        self.horizon = horizon
        self.model = cp_model.CpModel()
        self.arrivals: Dict[tuple, cp_model.IntVar] = {}
        self.departures: Dict[tuple, cp_model.IntVar] = {}

    def build_model(self):
        for train in self.trains:
            for idx, st_id in enumerate(train.route):
                arr = self.model.NewIntVar(0, self.horizon, f"arr_{train.id}_{st_id}")
                dep = self.model.NewIntVar(0, self.horizon, f"dep_{train.id}_{st_id}")
                self.arrivals[(train.id, st_id)] = arr
                self.departures[(train.id, st_id)] = dep

                if idx == 0:
                    self.model.Add(arr == dep)
                    self.model.Add(dep >= train.earliest_departure)
                    self.model.Add(dep <= train.latest_departure)
                elif idx == len(train.route) - 1:
                    self.model.Add(dep == arr)
                else:
                    self.model.Add(dep >= arr + train.min_dwell)
                    self.model.Add(dep <= arr + train.max_dwell)

            for u, v in train.get_segments():
                seg = self.network.segments[(u, v)]
                run_time = round(seg.travel_time * train.speed_factor)
                self.model.Add(self.arrivals[(train.id, v)] == self.departures[(train.id, u)] + run_time)

        processed_physical_tracks = set()
        for (u, v), seg in self.network.segments.items():
            track_key = tuple(sorted((u, v))) if seg.is_single_track else (u, v)
            if track_key in processed_physical_tracks:
                continue
            processed_physical_tracks.add(track_key)

            track_intervals = []
            for train in self.trains:
                for t_u, t_v in train.get_segments():
                    matches_track = (
                        (seg.is_single_track and set((t_u, t_v)) == set((u, v))) or
                        (not seg.is_single_track and (t_u, t_v) == (u, v))
                    )
                    if matches_track:
                        start_var = self.departures[(train.id, t_u)]
                        end_var = self.arrivals[(train.id, t_v)]
                        duration = self.model.NewIntVar(0, self.horizon, f"dur_{train.id}_{t_u}_{t_v}")
                        self.model.Add(duration == (end_var - start_var) + seg.headway)

                        interval = self.model.NewIntervalVar(
                            start_var, duration, end_var + seg.headway, f"int_{train.id}_{t_u}_{t_v}"
                        )
                        track_intervals.append(interval)

            if len(track_intervals) > 1:
                self.model.AddNoOverlap(track_intervals)

        for st_id, station in self.network.stations.items():
            station_intervals = []
            demands = []
            for train in self.trains:
                if st_id in train.route and st_id != train.route[0] and st_id != train.route[-1]:
                    arr = self.arrivals[(train.id, st_id)]
                    dep = self.departures[(train.id, st_id)]
                    dur = self.model.NewIntVar(0, self.horizon, f"dwell_{train.id}_{st_id}")
                    self.model.Add(dur == dep - arr)

                    interval = self.model.NewIntervalVar(arr, dur, dep, f"st_int_{train.id}_{st_id}")
                    station_intervals.append(interval)
                    demands.append(1)

            if len(station_intervals) > station.platforms:
                self.model.AddCumulative(station_intervals, demands, station.platforms)

        # Priority-weighted objective
        total_weighted_time = sum(
            t.priority * (self.arrivals[(t.id, t.route[-1])] - t.earliest_departure)
            for t in self.trains
        )
        self.model.Minimize(total_weighted_time)

    def solve(self):
        self.build_model()
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 30.0
        status = solver.Solve(self.model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, solver.StatusName(status), 0

        schedule = {}
        for train in self.trains:
            stops = []
            for st_id in train.route:
                stops.append({
                    "station": st_id,
                    "arrival": solver.Value(self.arrivals[(train.id, st_id)]),
                    "departure": solver.Value(self.departures[(train.id, st_id)])
                })
            schedule[train.id] = stops
        return schedule, solver.StatusName(status), solver.ObjectiveValue()


# 3. HELPER & VISUALIZATION FUNCTIONS

def format_time(minutes: int) -> str:
    h = (minutes // 60) % 24
    m = minutes % 60
    return f"{h:02d}:{m:02d}"


def parse_time(time_str: str) -> int:
    """Converts 'HH:MM' into minutes from midnight."""
    parts = time_str.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def export_to_csv(schedule: Dict[str, List[dict]], filename: str = "timetable.csv"):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Train ID", "Station", "Arrival", "Departure", "Wait (mins)"])
        for train_id, stops in schedule.items():
            for s in stops:
                wait = s["departure"] - s["arrival"]
                writer.writerow([train_id, s["station"], format_time(s["arrival"]), format_time(s["departure"]), wait])
    print(f"\n[OK] Timetable exported to '{filename}'.")


def plot_timetable(schedule: Dict[str, List[dict]], network: RailwayNetwork, station_order: List[str]):
    station_y = {st: idx for idx, st in enumerate(station_order)}
    labels = [f"{st} ({network.stations[st].name})" for st in station_order]

    plt.figure(figsize=(11, 6))
    for train_id, stops in schedule.items():
        times, y_vals = [], []
        for stop in stops:
            y = station_y[stop["station"]]
            times.append(stop["arrival"])
            y_vals.append(y)
            if stop["departure"] != stop["arrival"]:
                times.append(stop["departure"])
                y_vals.append(y)

        style = "--" if "FRT" in train_id.upper() else "-"
        plt.plot(times, y_vals, marker="o", linestyle=style, linewidth=2, label=train_id)

    plt.yticks(range(len(station_order)), labels)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_time(int(x))))

    plt.xlabel("Time of Day")
    plt.ylabel("Stations")
    plt.title("Conflict-Free Train Timetable (Time-Space Diagram)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


# 4. INTERACTIVE CLI APPLICATION

def create_default_scenario():
    net = RailwayNetwork()
    net.add_station("A", "Central Terminal", platforms=4)
    net.add_station("B", "Oakwood Loop", platforms=2)
    net.add_station("C", "Riverdale Junction", platforms=2)
    net.add_station("D", "Harbor Station", platforms=4)

    net.add_segment("A", "B", travel_time=15, is_single_track=True, headway=3)
    net.add_segment("B", "C", travel_time=20, is_single_track=True, headway=3)
    net.add_segment("C", "D", travel_time=12, is_single_track=True, headway=3)

    trains = [
        Train("EXP_101", "Morning Express", ["A", "B", "C", "D"], 480, 505, min_dwell=0, speed_factor=0.8, priority=5),
        Train("REG_102", "Local Eastbound", ["A", "B", "C", "D"], 485, 530, min_dwell=2, speed_factor=1.0, priority=2),
        Train("EXP_201", "Harbor Express",  ["D", "C", "B", "A"], 482, 515, min_dwell=0, speed_factor=0.8, priority=5),
        Train("FRT_301", "Heavy Freight",   ["D", "C", "B", "A"], 475, 540, min_dwell=2, max_dwell=30, speed_factor=1.4, priority=1),
    ]
    return net, trains, ["A", "B", "C", "D"]


def interactive_add_train(trains: List[Train], station_order: List[str]):
    print("\n--- Add a New Train ---")
    t_id = input("Train ID (e.g., EXP_105 or FRT_302): ").strip().upper()
    if any(t.id == t_id for t in trains):
        print("[!] A train with that ID already exists.")
        return

    direction = input("Direction? [1] Eastbound (A -> D)  [2] Westbound (D -> A): ").strip()
    route = list(station_order) if direction != "2" else list(reversed(station_order))

    t_type = input("Train Type? [1] Express (Fast, Priority 5)  [2] Regional (Normal, Priority 2)  [3] Freight (Slow, Priority 1): ").strip()
    if t_type == "1":
        speed, priority, min_d = 0.8, 5, 0
    elif t_type == "3":
        speed, priority, min_d = 1.4, 1, 2
    else:
        speed, priority, min_d = 1.0, 2, 2

    dep_str = input("Earliest Departure Time (HH:MM, e.g., 08:15): ").strip()
    try:
        earliest = parse_time(dep_str)
    except ValueError:
        print("[!] Invalid time format. Use HH:MM.")
        return

    window = int(input("Max departure flexibility in minutes (e.g., 30): ").strip() or "30")
    trains.append(Train(t_id, f"Custom_{t_id}", route, earliest, earliest + window, min_dwell=min_d, max_dwell=30, speed_factor=speed, priority=priority))
    print(f"[OK] Added {t_id} ({' -> '.join(route)}) starting at {format_time(earliest)}.")


def interactive_toggle_track(net: RailwayNetwork):
    print("\n--- Track Segments ---")
    pairs = [("A", "B"), ("B", "C"), ("C", "D")]
    for idx, (u, v) in enumerate(pairs, 1):
        seg = net.segments[(u, v)]
        mode = "SINGLE-TRACK (Conflict prone)" if seg.is_single_track else "DOUBLE-TRACK (Parallel)"
        print(f"  [{idx}] {u} <-> {v} | Travel: {seg.travel_time}m | Mode: {mode}")

    choice = input("Select segment number to toggle Single/Double track (or Enter to cancel): ").strip()
    if choice in ("1", "2", "3"):
        u, v = pairs[int(choice) - 1]
        seg = net.segments[(u, v)]
        new_mode = not seg.is_single_track
        net.add_segment(u, v, seg.travel_time, is_single_track=new_mode, headway=seg.headway)
        print(f"[OK] {u} <-> {v} is now {'SINGLE-TRACK' if new_mode else 'DOUBLE-TRACK'}.")


def interactive_delay_train(trains: List[Train]):
    print("\n--- Inject Departure Delay ---")
    for idx, t in enumerate(trains, 1):
        print(f"  [{idx}] {t.id} (Current Earliest Dep: {format_time(t.earliest_departure)})")
    choice = input("Select train number to delay: ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(trains):
        train = trains[int(choice) - 1]
        mins = int(input(f"Delay {train.id} by how many minutes? "))
        train.earliest_departure += mins
        train.latest_departure += mins
        print(f"[OK] {train.id} delayed by {mins}m. New earliest departure: {format_time(train.earliest_departure)}.")


def run_and_print(net: RailwayNetwork, trains: List[Train]):
    print("\nSolving CSP model...")
    solver = TimetablingSolver(net, trains)
    schedule, status, obj = solver.solve()

    if schedule is None:
        print(f"\n[FAILED] Solver Status: {status}. Constraints are too tight! Try widening departure windows or adding double-track.")
        return None

    print(f"\n=======================================================")
    print(f" Status: {status} | Weighted Delay Cost: {obj:.0f}")
    print(f"=======================================================")
    for train in trains:
        stops = schedule[train.id]
        start_delay = stops[0]["departure"] - train.earliest_departure
        wait_time = sum(s["departure"] - s["arrival"] for s in stops[1:-1])
        print(f"\n[{train.id}] (Priority {train.priority} | Start Delay: +{start_delay}m | En-route Wait: {wait_time}m)")
        for s in stops:
            dwell = s["departure"] - s["arrival"]
            note = f"  <-- Held {dwell}m" if dwell > 0 and s != stops[0] and s != stops[-1] else ""
            print(f"   Station {s['station']}: Arr {format_time(s['arrival'])} | Dep {format_time(s['departure'])}{note}")
    return schedule


def main():
    net, trains, station_order = create_default_scenario()
    last_schedule = run_and_print(net, trains)

    while True:
        print("\n-------------------------------------------------------")
        print(" INTERACTIVE TRAIN DISPATCHER MENU")
        print("-------------------------------------------------------")
        print("  1. Show Time-Space Chart (Pop-up Graph)")
        print("  2. Add a New Train")
        print("  3. Remove a Train")
        print("  4. Toggle Single-Track / Double-Track Segment")
        print("  5. Inject a Delay into a Train")
        print("  6. Export Timetable to CSV")
        print("  7. Reset to Default Scenario")
        print("  0. Exit")

        choice = input("\nEnter your choice (0-7): ").strip()

        if choice == "1":
            if last_schedule:
                plot_timetable(last_schedule, net, station_order)
            else:
                print("[!] No valid schedule to plot right now.")

        elif choice == "2":
            interactive_add_train(trains, station_order)
            last_schedule = run_and_print(net, trains)

        elif choice == "3":
            for idx, t in enumerate(trains, 1):
                print(f"  [{idx}] {t.id}")
            rem = input("Select train number to remove: ").strip()
            if rem.isdigit() and 1 <= int(rem) <= len(trains):
                removed = trains.pop(int(rem) - 1)
                print(f"[OK] Removed {removed.id}.")
                if trains:
                    last_schedule = run_and_print(net, trains)

        elif choice == "4":
            interactive_toggle_track(net)
            last_schedule = run_and_print(net, trains)

        elif choice == "5":
            interactive_delay_train(trains)
            last_schedule = run_and_print(net, trains)

        elif choice == "6":
            if last_schedule:
                export_to_csv(last_schedule)
            else:
                print("[!] Nothing to export.")

        elif choice == "7":
            net, trains, station_order = create_default_scenario()
            print("[OK] Scenario reset.")
            last_schedule = run_and_print(net, trains)

        elif choice == "0":
            print("Exiting Train Timetable Solver. Goodbye!")
            break
        else:
            print("[!] Invalid option, please enter 0-7.")


if __name__ == "__main__":
    main()
