from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from ortools.sat.python import cp_model


# ==========================================
# 1. INFRASTRUCTURE & TRAIN DATA MODELS
# ==========================================

@dataclass
class Station:
    id: str
    name: str
    platforms: int  # Maximum trains allowed at the station simultaneously


@dataclass
class TrackSegment:
    from_station: str
    to_station: str
    travel_time: int       # Base travel time in minutes
    is_single_track: bool  # True if opposing trains cannot pass on this segment
    headway: int           # Minimum safety gap (minutes) between consecutive trains


class RailwayNetwork:
    def __init__(self):
        self.stations: Dict[str, Station] = {}
        self.segments: Dict[Tuple[str, str], TrackSegment] = {}

    def add_station(self, station_id: str, name: str, platforms: int):
        self.stations[station_id] = Station(station_id, name, platforms)

    def add_segment(self, u: str, v: str, travel_time: int, is_single_track: bool = True, headway: int = 3):
        self.segments[(u, v)] = TrackSegment(u, v, travel_time, is_single_track, headway)
        # If single-track, the reverse direction shares the exact same physical track
        if is_single_track:
            self.segments[(v, u)] = TrackSegment(v, u, travel_time, is_single_track, headway)


@dataclass
class Train:
    id: str
    name: str
    route: List[str]            # Ordered list of station IDs
    earliest_departure: int     # Minutes from midnight (e.g., 480 = 08:00)
    latest_departure: int
    min_dwell: int = 2          # Minimum stop time at intermediate stations
    max_dwell: int = 15         # Maximum allowed wait time at a station
    speed_factor: float = 1.0   # 1.0 = normal, <1.0 = express, >1.0 = freight

    def get_segments(self) -> List[Tuple[str, str]]:
        return [(self.route[i], self.route[i + 1]) for i in range(len(self.route) - 1)]


# ==========================================
# 2. CP-SAT CSP SOLVER ENGINE
# ==========================================

class TimetablingSolver:
    def __init__(self, network: RailwayNetwork, trains: List[Train], horizon: int = 1440):
        self.network = network
        self.trains = trains
        self.horizon = horizon  # Time horizon in minutes (1440 = 24 hours)
        self.model = cp_model.CpModel()
        
        self.arrivals: Dict[tuple, cp_model.IntVar] = {}
        self.departures: Dict[tuple, cp_model.IntVar] = {}

    def build_model(self):
        # 1. Create Arrival, Departure, and Journey Constraints per Train
        for train in self.trains:
            for idx, st_id in enumerate(train.route):
                arr = self.model.NewIntVar(0, self.horizon, f"arr_{train.id}_{st_id}")
                dep = self.model.NewIntVar(0, self.horizon, f"dep_{train.id}_{st_id}")
                self.arrivals[(train.id, st_id)] = arr
                self.departures[(train.id, st_id)] = dep

                if idx == 0:
                    # Origin station: enforce departure window
                    self.model.Add(arr == dep)
                    self.model.Add(dep >= train.earliest_departure)
                    self.model.Add(dep <= train.latest_departure)
                elif idx == len(train.route) - 1:
                    # Destination station: train terminates upon arrival
                    self.model.Add(dep == arr)
                else:
                    # Intermediate station: enforce dwell time bounds
                    self.model.Add(dep >= arr + train.min_dwell)
                    self.model.Add(dep <= arr + train.max_dwell)

            # Segment running times
            for u, v in train.get_segments():
                seg = self.network.segments[(u, v)]
                run_time = round(seg.travel_time * train.speed_factor)
                self.model.Add(self.arrivals[(train.id, v)] == self.departures[(train.id, u)] + run_time)

        # 2. Single-Track & Headway Conflict Avoidance (NoOverlap on Track Segments)
        processed_physical_tracks = set()
        for (u, v), seg in self.network.segments.items():
            # Canonical key so single-track (A,B) and (B,A) share one resource pool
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
                        
                        # Extend interval by safety headway to prevent rear-end or head-on collisions
                        duration = self.model.NewIntVar(0, self.horizon, f"dur_{train.id}_{t_u}_{t_v}")
                        self.model.Add(duration == (end_var - start_var) + seg.headway)
                        
                        interval = self.model.NewIntervalVar(
                            start_var, duration, end_var + seg.headway, f"int_{train.id}_{t_u}_{t_v}"
                        )
                        track_intervals.append(interval)

            if len(track_intervals) > 1:
                self.model.AddNoOverlap(track_intervals)

        # 3. Station Platform Capacity Constraints (Cumulative Constraint)
        for st_id, station in self.network.stations.items():
            station_intervals = []
            demands = []
            for train in self.trains:
                if st_id in train.route:
                    if st_id != train.route[0] and st_id != train.route[-1]:
                        arr = self.arrivals[(train.id, st_id)]
                        dep = self.departures[(train.id, st_id)]
                        dur = self.model.NewIntVar(0, self.horizon, f"dwell_{train.id}_{st_id}")
                        self.model.Add(dur == dep - arr)
                        
                        interval = self.model.NewIntervalVar(arr, dur, dep, f"st_int_{train.id}_{st_id}")
                        station_intervals.append(interval)
                        demands.append(1)

            if len(station_intervals) > station.platforms:
                self.model.AddCumulative(station_intervals, demands, station.platforms)

        # 4. Objective Function: Minimize total journey time + departure delays
        total_travel_time = sum(
            self.arrivals[(t.id, t.route[-1])] - t.earliest_departure
            for t in self.trains
        )
        self.model.Minimize(total_travel_time)

    def solve(self) -> Dict[str, List[dict]]:
        self.build_model()
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 30.0
        status = solver.Solve(self.model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError("No conflict-free timetable found! Try relaxing constraints or adding passing loops.")

        print(f"Solution Status: {solver.StatusName(status)} | Objective Cost: {solver.ObjectiveValue()} mins")
        
        schedule = {}
        for train in self.trains:
            stops = []
            for st_id in train.route:
                arr_val = solver.Value(self.arrivals[(train.id, st_id)])
                dep_val = solver.Value(self.departures[(train.id, st_id)])
                stops.append({
                    "station": st_id,
                    "arrival": arr_val,
                    "departure": dep_val
                })
            schedule[train.id] = stops
        return schedule


# ==========================================
# 3. VISUALIZATION & HELPERS
# ==========================================

def format_time(minutes: int) -> str:
    h = (minutes // 60) % 24
    m = minutes % 60
    return f"{h:02d}:{m:02d}"


def plot_timetable(schedule: Dict[str, List[dict]], station_order: List[str]):
    station_y = {st: idx for idx, st in enumerate(station_order)}
    
    plt.figure(figsize=(11, 6))
    for train_id, stops in schedule.items():
        times = []
        y_vals = []
        for stop in stops:
            y = station_y[stop["station"]]
            times.append(stop["arrival"])
            y_vals.append(y)
            if stop["departure"] != stop["arrival"]:
                times.append(stop["departure"])
                y_vals.append(y)
                
        plt.plot(times, y_vals, marker="o", linewidth=2, label=train_id)

    plt.yticks(range(len(station_order)), station_order)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_time(int(x))))
    
    plt.xlabel("Time of Day")
    plt.ylabel("Stations")
    plt.title("Conflict-Free Train Timetable (Time-Space Diagram)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ==========================================
# 4. MAIN EXECUTION
# ==========================================

def main():
    # 1. Build Railway Network (A <-> B <-> C <-> D)
    net = RailwayNetwork()
    net.add_station("A", "Central Terminal", platforms=4)
    net.add_station("B", "Oakwood Passing Loop", platforms=2)
    net.add_station("C", "Riverdale Junction", platforms=2)
    net.add_station("D", "Harbor Station", platforms=4)

    # Single-track segments between stations (headway = 3 mins)
    net.add_segment("A", "B", travel_time=15, is_single_track=True, headway=3)
    net.add_segment("B", "C", travel_time=20, is_single_track=True, headway=3)
    net.add_segment("C", "D", travel_time=12, is_single_track=True, headway=3)

    # 2. Define Competing Trains (08:00 = 480 mins)
    trains = [
        Train("EXP_101", "Morning Express", ["A", "B", "C", "D"], earliest_departure=480, latest_departure=500, speed_factor=0.8),
        Train("REG_102", "Local Eastbound", ["A", "B", "C", "D"], earliest_departure=485, latest_departure=520, speed_factor=1.0),
        Train("EXP_201", "Harbor Express",  ["D", "C", "B", "A"], earliest_departure=482, latest_departure=510, speed_factor=0.8),
        Train("FRT_301", "Heavy Freight",   ["D", "C", "B", "A"], earliest_departure=475, latest_departure=530, speed_factor=1.4, max_dwell=25),
    ]

    # 3. Solve CSP
    solver = TimetablingSolver(net, trains)
    schedule = solver.solve()

    # 4. Print Timetable
    for train_id, stops in schedule.items():
        print(f"\n--- {train_id} ---")
        for s in stops:
            print(f"  Station {s['station']}: Arr {format_time(s['arrival'])} | Dep {format_time(s['departure'])}")

    # 5. Visualize
    plot_timetable(schedule, ["A", "B", "C", "D"])


if __name__ == "__main__":
    main()