"""Fast vector search with HNSW: a graph you walk through, getting closer at each step."""

import heapq
import math
import random
from pathlib import Path

import numpy as np

from hybrid_search.exact import normalize
from hybrid_search.top import Hit

Near = tuple[float, int]  # distance, document number
SAME = 1e-6  # closer than this is a copy; the rest is rounding


class HNSWIndex:
    def __init__(self, size: int, m: int = 16, ef_build: int = 100, seed: int = 0) -> None:
        self.size = size  # numbers in each vector
        self.m = m  # links per document on the upper layers; the bottom layer allows twice that
        self.ef_build = ef_build  # how many candidates to weigh up when adding a document
        self.count = 0
        self.vectors = np.zeros((0, size), dtype=np.float32)
        # The bottom layer holds everyone, so its links are one block of numbers, not many lists.
        self.links = np.zeros((0, 2 * m), dtype=np.int32)
        self.link_counts = np.zeros(0, dtype=np.int32)
        self.upper: list[dict[int, list[int]]] = []  # layer 1, layer 2, ...
        # Copies stay out of the graph. Many of them would fill up each other's links, and the way
        # to everything else would be lost.
        self.copies: dict[int, list[int]] = {}
        self.entry = -1  # where every search starts: a document on the top layer
        self._random = random.Random(seed)
        self._seen = np.zeros(0, dtype=np.int64)  # the last search that visited each document
        self._search_number = 0

    # Adding

    def add(self, vector: np.ndarray) -> int:
        """Add a vector and return its number: 0 for the first, then 1, and so on."""
        new, vector = self.count, normalize(vector)
        self._make_room()
        self.vectors[new] = vector
        self.count += 1
        # Each layer holds about 1 in m of the one below, like a map with fewer and fewer roads.
        level = int(-math.log(1 - self._random.random()) / math.log(self.m))
        old_top = len(self.upper)
        found: list[tuple[int, list[Near]]] = []  # for each layer, the documents close by
        if new > 0:
            near = [(self._distance(vector, self.entry), self.entry)]
            for number in range(old_top, level, -1):
                near = self._walk(vector, near, 1, number)
            for number in range(min(level, old_top), -1, -1):
                near = self._walk(vector, near, self.ef_build, number)
                found.append((number, near))
            if near[0][0] < SAME:
                self.copies.setdefault(near[0][1], []).append(new)
                return new
        for layer in self.upper[:level]:
            layer[new] = []
        self.upper += [{new: []} for _ in range(level - old_top)]
        if new == 0 or level > old_top:
            self.entry = new
        for number, near in found:
            limit = self.m if number else 2 * self.m
            chosen = self._choose(near, self.m)
            self._set_links(new, chosen, number)
            for other in chosen:
                self._link_back(other, new, limit, number)
        return new

    def _make_room(self) -> None:
        if self.count < len(self.vectors):
            return
        extra = max(1024, self.count)  # double each time, so copying stays rare
        self.vectors = np.vstack([self.vectors, np.zeros((extra, self.size), dtype=np.float32)])
        self.links = np.vstack([self.links, np.zeros((extra, 2 * self.m), dtype=np.int32)])
        self.link_counts = np.concatenate([self.link_counts, np.zeros(extra, dtype=np.int32)])
        self._seen = np.concatenate([self._seen, np.zeros(extra, dtype=np.int64)])

    def _neighbours(self, number: int, layer: int) -> np.ndarray:
        if layer == 0:
            return self.links[number, : self.link_counts[number]]
        return np.array(self.upper[layer - 1][number], dtype=np.int32)

    def _set_links(self, number: int, links: list[int], layer: int) -> None:
        if layer:
            self.upper[layer - 1][number] = links
        else:
            self.links[number, : len(links)] = links
            self.link_counts[number] = len(links)

    def _link_back(self, number: int, new: int, limit: int, layer: int) -> None:
        links = [*self._neighbours(number, layer).tolist(), new]
        if len(links) > limit:
            distances = 1 - self.vectors[links] @ self.vectors[number]
            links = self._choose(sorted(zip(distances.tolist(), links, strict=True)), limit)
        self._set_links(number, links, layer)

    def _choose(self, near: list[Near], limit: int) -> list[int]:
        """Pick links that lead in different directions, not only the closest ones.

        A candidate closer to a link already chosen than to us adds little: we can get there
        through that link. Linking only to the closest would cut clusters off from each other.
        """
        if len(near) <= limit:
            return [number for _, number in near]
        numbers = [number for _, number in near]
        found = self.vectors[numbers]
        between = 1 - found @ found.T
        chosen: list[int] = []
        closest = np.full(len(near), np.inf, dtype=np.float32)  # to anything chosen so far
        for i, (distance, _) in enumerate(near):
            if distance < closest[i]:
                chosen.append(i)
                if len(chosen) == limit:
                    break
                np.minimum(closest, between[i], out=closest)
        # Fill the free places with the closest ones left out, so nobody ends up with few links.
        taken = set(chosen)
        spare = (i for i in range(len(near)) if i not in taken)
        chosen += [i for i, _ in zip(spare, range(limit - len(chosen)), strict=False)]
        return [numbers[i] for i in chosen]

    # Searching

    def search(self, query: np.ndarray, k: int = 10, ef: int = 100) -> list[Hit]:
        """The k closest documents, almost always. A higher `ef` is slower and misses fewer."""
        if self.count == 0 or k <= 0:
            return []
        query = normalize(query)
        near = [(self._distance(query, self.entry), self.entry)]
        for layer in range(len(self.upper), 0, -1):
            near = self._walk(query, near, 1, layer)
        near = self._walk(query, near, max(ef, k), 0)
        if self.copies:
            near = sorted((d, n) for d, found in near for n in (found, *self.copies.get(found, ())))
        return [(number, 1 - distance) for distance, number in near[:k]]

    def _distance(self, vector: np.ndarray, number: int) -> float:
        return float(1 - self.vectors[number] @ vector)

    def _walk(self, query: np.ndarray, start: list[Near], ef: int, layer: int) -> list[Near]:
        """From `start`, keep stepping to closer neighbours. Returns the `ef` closest, in order."""
        self._search_number += 1  # marks who was visited, without clearing a big array each time
        seen, now = self._seen, self._search_number
        seen[[number for _, number in start]] = now
        waiting = list(start)  # closest first
        heapq.heapify(waiting)
        best = [(-distance, number) for distance, number in start]  # furthest first
        heapq.heapify(best)
        while waiting:
            distance, number = heapq.heappop(waiting)
            if distance > -best[0][0] and len(best) >= ef:
                break  # everything still waiting is further away than what we have
            fresh = self._neighbours(number, layer)
            fresh = fresh[seen[fresh] != now]
            if not len(fresh):
                continue
            seen[fresh] = now
            distances = (1 - self.vectors[fresh] @ query).tolist()
            for d, n in zip(distances, fresh.tolist(), strict=True):
                if len(best) < ef:
                    heapq.heappush(best, (-d, n))
                elif d < -best[0][0]:
                    heapq.heapreplace(best, (-d, n))
                else:
                    continue
                heapq.heappush(waiting, (d, n))
        return sorted((-d, n) for d, n in best)

    # Saving

    def save(self, folder: Path) -> None:
        np.save(folder / "vectors.npy", self.vectors[: self.count])
        upper = [(k, a, b) for k, layer in enumerate(self.upper) for a in layer for b in layer[a]]
        alone = [(k, a, -1) for k, layer in enumerate(self.upper) for a in layer if not layer[a]]
        copies = [(a, b) for a, same in self.copies.items() for b in same]
        np.savez(
            folder / "hnsw.npz",
            settings=np.array([self.size, self.m, self.ef_build, self.entry, len(self.upper)]),
            links=self.links[: self.count],
            link_counts=self.link_counts[: self.count],
            upper=np.array(upper + alone, dtype=np.int32).reshape(-1, 3),
            copies=np.array(copies, dtype=np.int32).reshape(-1, 2),
        )

    @classmethod
    def load(cls, folder: Path) -> "HNSWIndex":
        with np.load(folder / "hnsw.npz") as data:
            size, m, ef_build, entry, layers = data["settings"].tolist()
            index = cls(size, m, ef_build)
            index.links, index.link_counts = data["links"], data["link_counts"]
            upper = data["upper"].tolist()
            for a, b in data["copies"].tolist():
                index.copies.setdefault(a, []).append(b)
        index.vectors = np.load(folder / "vectors.npy")
        index.count, index.entry = len(index.vectors), entry
        index._random.seed(index.count)  # new documents get fresh levels, not the first ones again
        index._seen = np.zeros(index.count, dtype=np.int64)
        index.upper = [{} for _ in range(layers)]
        for layer, a, b in upper:
            links = index.upper[layer].setdefault(a, [])
            if b >= 0:
                links.append(b)
        return index
