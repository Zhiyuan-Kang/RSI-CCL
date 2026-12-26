#include "../native/dag_scheduler.h"
#include <cassert>
#include <functional>
#include <iostream>

bool fails(const std::function<void()>& action) {
  try { action(); } catch (const std::exception&) { return true; }
  return false;
}
int main() {
  // Root IDs need not be topologically sorted: stage 0 waits on stage 3.
  DagScheduler d({{0, {{3}, 1}}, {1, {{}, 2}}, {2, {{1, 3}, 1}}, {3, {{}, 1}}});
  assert((d.take_ready() == std::vector<int>{1, 3}));
  assert(d.take_ready().empty()); // Scheduled roots cannot be scheduled twice.
  assert(fails([&]{ d.complete_qp(1); }));
  d.start(1); d.start(3);
  assert(fails([&]{ d.start(1); }));
  assert(!d.complete_qp(1));
  assert(d.take_ready().empty()); // Partial stage completion is insufficient.
  assert(d.complete_qp(3));
  assert((d.take_ready() == std::vector<int>{0})); // Unrelated root 1 is still active.
  assert(!d.done(1));
  d.start(0); assert(d.complete_qp(0));
  assert(d.take_ready().empty()); // Join 2 requires BOTH predecessors.
  assert(d.complete_qp(1));
  assert((d.take_ready() == std::vector<int>{2}));
  d.start(2); assert(d.complete_qp(2));
  assert(d.take_ready().empty());
  assert(fails([&]{ d.complete_qp(2); }));
  assert(fails([]{ DagScheduler cycle({{0, {{1}, 1}}, {1, {{0}, 1}}}); }));
  assert(fails([]{ DagScheduler missing({{0, {{1}, 1}}}); }));
  assert(fails([]{ DagScheduler empty({{0, {{}, 0}}}); }));
  std::cout << "DAG scheduler state-machine checks passed\n";
}
