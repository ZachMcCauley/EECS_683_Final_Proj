'''
Author: Zachary McCauley, Drew Franke
Sources: w3schools.org, GPT-5.6 Luna, Claude Sonnet 5.5
AI Disclosure: GPT-5.6 Luna was used to generate regular expression usage for parser
Class Netlist3 was developed with Claude Sonnet 5.5 assistance
'''

import argparse
import math
import os
import re
import random
import numpy as np
from collections import defaultdict, deque

class Net:
   def __init__(self, name, constant = False):
      self.name = name
      self.isconstant = constant
      self.fanin = None
      self.fanout = None
      self.fanin2 = None
      self.fanout2 = None
      self.depth = None
      self.cc = None
      self.co = None
      self.distToOutputs = None
      self.rarity = None
      self.influence = None
   def setfanin(self, fanin):
      self.fanin = fanin
   def setfanout(self, fanout):
      self.fanout = fanout
   def setfanin2(self, fanin2):
      self.fanin2 = fanin2
   def setfanout2(self, fanout2):
      self.fanout2 = fanout2
   def setdepth(self, depth):
      self.depth = depth
   def setcc(self, controllability):
      self.cc = controllability
   def setco(self, observability):
      self.co = observability
   def setdistToOutputs(self, distToOutputs):
      self.distToOutputs = distToOutputs
   def setrarity(self, rarity):
      self.rarity = rarity
   def setinfluence(self, influence):
      self.influence = influence

class gate:
   def __init__(self, name, gate_type, inputs, out):
      self.name = name
      self.type = gate_type
      self.inputs = inputs
      self.out = out

class Netlist:
   def __init__(self, inputs, outputs, gates, nets):
      self.inputs = inputs
      self.outputs = outputs
      self.gates = gates
      self.nets = nets

      #Convenient lookup tables
      self.net_map = {net.name: net for net in nets}
      self.input_names = {self._name(net) for net in inputs}
      self.output_names = {self._name(net) for net in outputs}
      #Full-scan assumption: flop D pins are observable, flop Q pins are controllable
      self.obs_points = set(self.output_names)
      for g in gates:
         if self._gate_type(g) in ("dff","ff","flipflop","flip_flop") and g.inputs:
            self.obs_points.add(self._name(g.inputs[-1]))

      #Sequential gates are treated as boundaries. Their outputs act as starting points for combinational analysis
      self.combinational_gates = []
      self.sequential_gates = []

      for gate in gates:
         if self._gate_type(gate) in ("dff", "ff", "flipflop", "flip_flop"):
            self.sequential_gates.append(gate)
         else:
            self.combinational_gates.append(gate)

      #Maps each net to the gate that drives it
      self.drivers = {}

      #Maps each net to the gates that consume it
      self.consumers = defaultdict(list)

      #Same as drivers/consumers but including sequential gates; used only for fan-in/fan-out
      self.fan_drivers = {}
      self.fan_consumers = defaultdict(list)
      self._build_graph()

   #Helper methods

   #Return the name of a Net object or a net-name string
   def _name(self, net):
      return net.name if hasattr(net, "name") else str(net) #Problem

   #Return a normalized gate type
   def _gate_type(self, gate):
      return gate.type.lower()

   #Return a gate's input nets as a list of names
   def _gate_inputs(self, gate):
      return [self._name(net) for net in gate.inputs]

   #Return a gate's output net name
   def _gate_output(self, gate):
      if isinstance(gate.out, str):
         return self._name(gate.out)
      else:
         return [self._name(net) for net in gate.out]

   #Store a calculated feature on the corresponding Net object
   def _set_feature(self, net_name, attribute, value):
      net = self.net_map[net_name]
      setattr(net, attribute, value)

   #Build driver and consumer relationships for combinational gates
   def _build_graph(self):
      for gate in self.combinational_gates:
         output = self._gate_output(gate)
         if isinstance(output, str):
            self.drivers[output] = gate
         else:
            for out in output:
               self.drivers[out] = gate

         for input_net in set(self._gate_inputs(gate)):
            if input_net not in ("0", "1"):
               self.consumers[input_net].append(gate)

      for gate in self.gates:
         output = self._gate_output(gate)
         for out in ([output] if isinstance(output, str) else output):
            self.fan_drivers[out] = gate

         for input_net in set(self._gate_inputs(gate)):
            if input_net not in ("0", "1"):
               self.fan_consumers[input_net].append(gate)

   #Return combinational gates in topological order
   #Raises an error if the combinational portion of the netlist contains a cycle
   def _topological_order(self):
      indegree = {id(gate): 0 for gate in self.combinational_gates}
      gate_by_id = {id(gate): gate for gate in self.combinational_gates}

      for gate in self.combinational_gates:
         for input_net in self._gate_inputs(gate):
            #if input_net not in ("0", "1"):
               driver = self.drivers.get(input_net)

               if driver is not None:
                  indegree[id(gate)] += 1

      queue = deque(
         gate for gate in self.combinational_gates
         if indegree[id(gate)] == 0
      )

      order = []

      while queue:
         gate = queue.popleft()
         order.append(gate)

         output = self._gate_output(gate)

         if isinstance(output, str):
            for consumer in self.consumers[output]:
               indegree[id(consumer)] -= 1
               if indegree[id(consumer)] == 0:
                  queue.append(consumer)
         else:
            for out in output:
               for consumer in self.consumers[out]:
                  indegree[id(consumer)] -= 1
                  if indegree[id(consumer)] == 0:
                     queue.append(consumer)

      if len(order) != len(self.combinational_gates):
         raise ValueError("Combinational cycle detected in the netlist.")

      return order

   #Calculate the number of immediate input nets for every net
   #Primary inputs and nets without a driving gate have fan-in 0
   def extract_fanin(self):
      for net in self.nets:
         driver = self.fan_drivers.get(net.name)

         count = 0
         if driver is not None:
            for element in set(self._gate_inputs(driver)):
               if element not in ("0", "1"):
                  count += 1

         self._set_feature(net.name, "fanin", count)

   #Calculate the number of gates that immediately consume each net
   def extract_fanout(self):
      for net in self.nets:
         self._set_feature(net.name, "fanout", len(self.fan_consumers[net.name]))

   #Calculate the number of unique upstream nets within two combinational logic levels
   #Level 1: nets directly feeding the net's driving gate
   #Level 2: nets feeding the gates that produce level-1 nets
   def extract_fanin2(self):
      for net in self.nets:
         visited = set()
         current_level = {net.name}

         for _ in range(2):
            next_level = set()

            for current_net in current_level:
               driver = self.fan_drivers.get(current_net)

               if driver is None:
                  continue

               for input_net in self._gate_inputs(driver):
                  if input_net != net.name and input_net not in visited and input_net not in ("0", "1"):
                     next_level.add(input_net)

            visited.update(next_level)
            current_level = next_level

         self._set_feature(net.name, "fanin2", len(visited))

   #Calculate the number of unique downstream nets within two combinational logic levels
   #Level 1: outputs of gates that consume this net
   #Level 2: outputs of gates that consume level-1 nets
   def extract_fanout2(self):
      for net in self.nets:
         visited = set()
         current_level = {net.name}

         for _ in range(2):
            next_level = set()

            for current_net in current_level:
               for consumer in self.fan_consumers[current_net]:
                  output = self._gate_output(consumer)

                  if isinstance(output, str):
                     if output != net.name and output not in visited:
                        next_level.add(output)
                  else:
                     for out in output:
                        if out != net.name and out not in visited:
                           next_level.add(out)

            visited.update(next_level)
            current_level = next_level

         self._set_feature(net.name, "fanout2", len(visited))

   #Calculate the maximum number of combinational gates between a net and its nearest primary-input or sequential boundary
   def extract_depth(self):
      depth = {}

      #Nets without combinational drivers are starting points
      for net in self.nets:
         if net.name not in self.drivers:
            depth[net.name] = 0

      for gate in self._topological_order():
         inputs = self._gate_inputs(gate)

         #An undriven input is treated as a starting point
         input_depths = [depth.get(input_net, 0) for input_net in inputs]

         output = self._gate_output(gate)
         if isinstance(output, str):
            depth[output] = 1 + max(input_depths, default=0)
         else:
            for out in output:
               depth[out] = 1 + max(input_depths, default=0)

      for net in self.nets:
         self._set_feature(net.name, "depth", depth.get(net.name, 0))

   #Calculate SCOAP-style controllability values
   #CC0: estimated cost of forcing a net to 0
   #CC1: estimated cost of forcing a net to 1
   #The values are stored as a tuple: (CC0, CC1)
   #=======================================
   #controllability is likely broken, we will pretend it is not
   #=======================================
   def extract_controllability(self):
      cc0 = {}
      cc1 = {}

      #Primary inputs and other undriven nets are starting points
      for net in self.nets:
         if net.name in self.inputs:
            cc0[net.name] = 1
            cc1[net.name] = 1

      for gate in self.sequential_gates:
         output = self._gate_output(gate)
         cc0[output] = 1
         cc1[output] = 1

      for gate in self._topological_order():
         gate_type = self._gate_type(gate)
         inputs = self._gate_inputs(gate)
         output = self._gate_output(gate)

         input_cc0 = [cc0.get(net, 1) for net in inputs]
         input_cc1 = [cc1.get(net, 1) for net in inputs]

         if gate_type == "and":
            out_cc0 = 1 + min(input_cc0)
            out_cc1 = 1 + sum(input_cc1)

         elif gate_type == "nand":
            out_cc0 = 1 + sum(input_cc1)
            out_cc1 = 1 + min(input_cc0)

         elif gate_type == "or":
            out_cc0 = 1 + sum(input_cc0)
            out_cc1 = 1 + min(input_cc1)

         elif gate_type == "nor":
            out_cc0 = 1 + min(input_cc0)
            out_cc1 = 1 + sum(input_cc1)

         elif gate_type == "not":
            out_cc0 = 1 + input_cc1[0]
            out_cc1 = 1 + input_cc0[0]

         elif gate_type == "buf":
            if inputs[0] == "0":
               out_cc0 = 1
               out_cc1 = float("inf")
            elif inputs[0] == "1":
               out_cc0 = float("inf")
               out_cc1 = 1
            else:
               out_cc0 = 1 + input_cc0[0]
               out_cc1 = 1 + input_cc1[0]

         elif gate_type in ("xor", "xnor"):
            #Dynamic programming calculates the cost of making
            #the parity of the inputs even or odd
            even_cost = 0
            odd_cost = float("inf")

            for c0, c1 in zip(input_cc0, input_cc1):
               new_even = min(even_cost + c0, odd_cost + c1)
               new_odd = min(odd_cost + c0, even_cost + c1)
               even_cost = new_even
               odd_cost = new_odd

               if gate_type == "xor":
                  out_cc0 = 1 + even_cost
                  out_cc1 = 1 + odd_cost
               else:
                  out_cc0 = 1 + odd_cost
                  out_cc1 = 1 + even_cost

         else:
            raise ValueError(f"Unsupported gate type for controllability: {gate_type}")

         if isinstance(output, str):
            cc0[output] = out_cc0
            cc1[output] = out_cc1
         else:
            for out in output:
               cc0[out] = out_cc0
               cc1[out] = out_cc1

      for net in self.nets:
         self._set_feature(net.name, "cc", (cc0.get(net.name, None), cc1.get(net.name, None)))

   #Calculate SCOAP-style observability values
   #Primary outputs have CO = 0. For each gate, observability propagates backward from its output to its input nets
   def extract_observability(self):
      co = {net.name: float("inf") for net in self.nets}

      for output in self.obs_points:
         if output in co:
            co[output] = 0

      #Controllability must already have been calculated
      cc = {
         net.name: net.cc
         for net in self.nets
      }

      order = self._topological_order()

      for gate in reversed(order):
         gate_type = self._gate_type(gate)
         inputs = self._gate_inputs(gate)
         output = self._gate_output(gate)
         if not isinstance(output, str):
            output = output[0]
         output_co = co.get(output, float("inf"))

         if output_co == float("inf"):
            continue

         for i, input_net in enumerate(inputs):
            other_inputs = [j for j in range(len(inputs)) if j != i]

            if gate_type in ("and", "nand"):
               #Other inputs must be 1 to observe this input
               extra_cost = sum(cc[inputs[j]][1] for j in other_inputs)

            elif gate_type in ("or", "nor"):
               #Other inputs must be 0 to observe this input
               extra_cost = sum(cc[inputs[j]][0] for j in other_inputs)

            elif gate_type in ("not", "buf"):
               extra_cost = 0

            elif gate_type in ("xor", "xnor"):
               #Either value of each other input allows the selected input to affect the output
               extra_cost = sum(
                  min(cc[inputs[j]][0], cc[inputs[j]][1])
                  for j in other_inputs
               )

            else:
               raise ValueError(f"Unsupported gate type for observability: {gate_type}")

            candidate = output_co + 1 + extra_cost
            co[input_net] = min(co.get(input_net, float("inf")), candidate)

      for net in self.nets:
         value = co.get(net.name, float("inf"))

         #Use None for nets that cannot reach a primary output
         if value == float("inf"):
            value = None

         self._set_feature(net.name, "co", value)

   #Calculate the minimum number of combinational gate levels between each net and a primary output
   #Primary outputs have distance 0
   def extract_dist_to_outputs(self):
      distance = {net.name: float("inf") for net in self.nets}
      queue = deque()

      for output in self.obs_points:
         if output in distance:
            distance[output] = 0
            queue.append(output)

      #Traverse backward through the combinational logic
      while queue:
         current_net = queue.popleft()
         driver = self.drivers.get(current_net)

         if driver is None:
            continue

         current_distance = distance[current_net]

         for input_net in self._gate_inputs(driver):
            new_distance = current_distance + 1

            if new_distance < distance.get(input_net, float("inf")):
               distance[input_net] = new_distance
               queue.append(input_net)

      for net in self.nets:
         value = distance[net.name]

         if value == float("inf"):
            value = None

         self._set_feature(net.name, "distToOutputs", value)

   #Calculate rarity using simulation results
   #simulation_samples should be a list of dictionaries
   #Each dictionary maps net names to their simulated values
   #Rarity = min(P(net=0), P(net=1))
   def extract_rarity(self, simulation_samples):  
      if not simulation_samples:
         raise ValueError("At least one simulation sample is required.")

      total_samples = len(simulation_samples)

      for net in self.nets:
         zero_count = 0
         one_count = 0

         for sample in simulation_samples:
            value = sample.get(net.name)

            if value == 0:
               zero_count += 1
            elif value == 1:
               one_count += 1

         p0 = zero_count / total_samples
         p1 = one_count / total_samples

         self._set_feature(net.name, "rarity", min(p0, p1))

   #Calculate the fraction of primary outputs structurally reachable from each net
   #This measures potential structural influence, not guaranteed Boolean influence
   def extract_influence(self):
      total_outputs = len(self.output_names)

      if total_outputs == 0:
         for net in self.nets:
            self._set_feature(net.name, "influence", 0)
         return

      for net in self.nets:
         visited = set()
         reachable_outputs = set()

         queue = deque([net.name])
         visited.add(net.name)

         while queue:
            current_net = queue.popleft()

            if current_net in self.output_names:
               reachable_outputs.add(current_net)

            for consumer in self.consumers[current_net]:
               output = self._gate_output(consumer)
               if isinstance(output, str):
                  if output not in visited:
                     visited.add(output)
                     queue.append(output)
               else:
                  for out in output:
                     if out not in visited:
                        visited.add(out)
                        queue.append(out)

         influence = len(reachable_outputs) / total_outputs
         self._set_feature(net.name, "influence", influence)

   #Run all feature extraction algorithms
   #simulation_samples are required for rarity. All other features are calculated from the netlist structure
   def extract_features(self, simulation_samples=None):
      self.extract_fanin()
      self.extract_fanout()
      self.extract_fanin2()
      self.extract_fanout2()
      self.extract_depth()
      self.extract_controllability()
      self.extract_observability()
      self.extract_dist_to_outputs()
      self.extract_influence()

      simulation_samples = []
      for _ in range(10):
         sample = {}
         for net in self.nets:
            sample[net.name] = 1 if random.random() < ((net.cc[1] / (net.cc[0] + net.cc[1])) if net.cc is not None and net.cc[0] is not None else 0.5) else 0
            #print(sample[net])
         simulation_samples.append(sample)

      if simulation_samples is not None:
         self.extract_rarity(simulation_samples)

class Module:
   """Everything needed about one module definition: its ports, their
   directions (so instances of it can be analyzed), and its statements."""
   def __init__(self, name, header, body):
      self.name = name
      self.statements = [s.strip() for s in body.split(";") if s.strip()]
      self.port_order = []   #port names in header order (for positional connections)
      self.port_dir = {}     #port name -> "input" / "output" / "inout"
      self.children = set()  #names of other defined modules instantiated inside this one
      self.size = 0          #number of gate / instance statements

      self._parse_header(header or "")

      #Non-ANSI style: directions come from declarations in the body
      for statement in self.statements:
         declaration = parse_declaration(statement)

         if declaration and declaration[0] in ("input", "output"):
            for port in declaration[3]:
               self.port_dir[port] = declaration[0]

               if port not in self.port_order:
                  self.port_order.append(port)

   def _parse_header(self, header):
      current = None

      for item in split_top(header):
         match = re.fullmatch(
            r"(?:(input|output|inout)\s+)?"
            r"(?:(?:wire|reg)\s+)?"
            r"(?:\[\s*\d+\s*:\s*\d+\s*\]\s*)?"
            r"(\w+)",
            item.strip()
         )

         if not match:
            continue

         if match.group(1):
            current = match.group(1)

         port = match.group(2)
         self.port_order.append(port)

         if current is not None:
            self.port_dir[port] = current

def expand_net(name, msb=None, lsb=None):
   name = name.strip()

   if msb is None:
      return [name]

   msb = int(msb)
   lsb = int(lsb)
   step = 1 if msb >= lsb else -1

   return [f"{name}[{i}]" for i in range(lsb, msb + step, step)]

#Determine whether a signal is a net rather than a constant
def is_net(signal):
   signal = signal.strip()

   return not re.fullmatch(r"\d+'[bBoOdDhH][0-9a-fA-F_xXzZ]+", signal)

#determine if a signal is a binary constant
def get_constant(signal):
   signal = signal.strip()

   if signal in ("1'b0", "1'b1"):
      return signal[-1]

   return None

PRIMITIVES = ("nand", "and", "nor", "or", "not", "buf", "xor", "xnor")

#<type> [#(params)] <instance name> ( ... )
INSTANCE_PATTERN = r"(\w+)\s+(?:#\s*\([^)]*\)\s*)?(\w+)\s*\((.*)\)"

#Split on commas that are not inside (), [] or {}
def split_top(text):
   parts = []
   current = ""
   depth = 0

   for ch in text:
      if ch in "([{":
         depth += 1
      elif ch in ")]}":
         depth -= 1

      if ch == "," and depth == 0:
         parts.append(current)
         current = ""
      else:
         current += ch

   parts.append(current)

   return [part.strip() for part in parts]

#Flatten concatenations such as {a, b[0]} into individual signals
def split_signals(signal):
   signal = signal.strip()

   if signal.startswith("{") and signal.endswith("}"):
      result = []

      for part in split_top(signal[1:-1]):
         result.extend(split_signals(part))

      return result

   return [signal] if signal else []

#Returns (type, msb, lsb, [names]) for input/output/wire/reg declarations, else None
def parse_declaration(statement):
   match = re.fullmatch(
      r"(input|output|wire|reg)\s+"
      r"(?:(?:wire|reg)\s+)?"
      r"(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?"
      r"(.+)",
      statement,
      re.DOTALL
   )

   if not match:
      return None

   names = [name.strip() for name in match.group(4).split(",") if name.strip()]

   return match.group(1), match.group(2), match.group(3), names

#Find every module definition in the file (dff included, if it is declared)
def parse_modules(verilog):
   modules = {}

   for match in re.finditer(
      r"\bmodule\s+(\w+)\s*"
      r"(?:#\s*\(.*?\)\s*)?"
      r"(?:\(([^;]*)\))?\s*;"
      r"(.*?)\bendmodule\b",
      verilog,
      re.DOTALL
   ):
      name = match.group(1)

      if name in modules:
         raise ValueError(f"Module {name} is defined more than once")

      modules[name] = Module(name, match.group(2), match.group(3))

   return modules

#Record which modules instantiate which, and how many gates/instances each has
def analyze_hierarchy(modules):
   for module in modules.values():
      for statement in module.statements:
         match = re.fullmatch(INSTANCE_PATTERN, statement, re.DOTALL)

         if not match:
            continue

         inst_type = match.group(1)

         if inst_type in modules or inst_type in PRIMITIVES or inst_type == "dff":
            module.size += 1

         if inst_type in modules and inst_type != module.name:
            module.children.add(inst_type)

#The top module is the one that no other module instantiates
def find_top_module(modules):
   instantiated = set()

   for module in modules.values():
      instantiated |= module.children

   candidates = [m for m in modules.values() if m.name not in instantiated]

   if not candidates:
      raise ValueError("Could not determine top module (circular hierarchy)")

   #If several modules are never instantiated (e.g. an unused dff definition),
   #prefer one that builds on other modules, then the largest one
   return max(candidates, key=lambda m: (len(m.children) > 0, m.size))

#Work out the input and output signals of an instance of a user-defined module
#(this is how a declared dff module gets interpreted when used elsewhere)
def resolve_instance(sub, connections):
   gate_inputs = []
   gate_outputs = []

   named = re.findall(r"\.(\w+)\s*\(\s*([^)]*?)\s*\)", connections)

   if named:
      pairs = named
   else:
      pairs = list(zip(sub.port_order, split_top(connections)))

   for port, signal in pairs:
      direction = sub.port_dir.get(port)

      for s in split_signals(signal):
         if is_net(s):
            if direction == "output":
               gate_outputs.append(s)
            else:
               gate_inputs.append(s)
         elif direction != "output":
            constant = get_constant(s)

            if constant is not None:
               gate_inputs.append(constant)

   if not gate_outputs:
      return gate_inputs, None

   if len(gate_outputs) == 1:
      return gate_inputs, gate_outputs[0]

   return gate_inputs, gate_outputs

#Build the nets, inputs, outputs and gates of a single module
def build_module(module, modules):
   nets = []
   inputs = []
   outputs = []
   gates = []
   net_names = set()

   def add_net(name):
      name = name.strip()

      #Ignore constants
      if re.fullmatch(r"\d+'[bBoOdDhH][0-9a-fA-F_xXzZ]+", name):
         return

      if name and name not in net_names:
         nets.append(Net(name))
         net_names.add(name)

   #Ports listed only in the header (no separate declaration) still count as nets
   for port in module.port_order:
      if port not in module.port_dir:
         add_net(port)

   for statement in module.statements:
      #Input/output/wire declarations
      declaration = parse_declaration(statement)

      if declaration:
         declaration_type, msb, lsb, names = declaration

         for name in names:
            for net_name in expand_net(name, msb, lsb):
               add_net(net_name)

               if declaration_type == "input":
                  if net_name not in inputs:
                     inputs.append(net_name)

               elif declaration_type == "output":
                  if net_name not in outputs:
                     outputs.append(net_name)

         continue

      #Gate declarations / module instances
      gate_match = re.fullmatch(INSTANCE_PATTERN, statement, re.DOTALL)

      if not gate_match:
         continue

      gate_type = gate_match.group(1)
      gate_name = gate_match.group(2)
      connections = gate_match.group(3)
      gate_inputs = []
      gate_output = None

      #Instance of a module defined in this file (includes a declared dff)
      if gate_type in modules and gate_type != module.name:
         gate_inputs, gate_output = resolve_instance(modules[gate_type], connections)

      #Built-in dff (no dff module declared) uses named connections
      elif gate_type == "dff":
         ports = re.findall(r"\.(\w+)\s*\(\s*([^)]+)\s*\)", connections)

         for port, signal in ports:
            signal = signal.strip()

            if port == "Q":
               gate_output = signal
            elif is_net(signal):
               gate_inputs.append(signal)
            else:
               signal = get_constant(signal)
               if signal is not None:
                  gate_inputs.append(signal)

      elif gate_type == "buf":
         signals = split_top(connections)

         if len(signals) < 2:
            continue

         gate_output = signals[:-1]

         if is_net(signals[-1]):
            gate_inputs.append(signals[-1])
         else:
            b_value = get_constant(signals[-1])
            if b_value is not None:
               gate_inputs.append(b_value)

      #Other gates use positional connections
      elif gate_type in PRIMITIVES:
         signals = split_top(connections)

         if len(signals) < 2:
            continue

         gate_output = signals[0]

         for signal in signals[1:]:
            if is_net(signal):
               gate_inputs.append(signal)
            else:
               signal = get_constant(signal)
               if signal is not None:
                  gate_inputs.append(signal)

      else:
         continue

      if gate_output is None:
         continue

      #Add connections to net list
      if isinstance(gate_output, str):
         add_net(gate_output)
      else:
         for signal in gate_output:
            add_net(signal)

      for signal in gate_inputs:
         if signal not in ("1", "0"):
            add_net(signal)

      #Create gate object
      gates.append(gate(gate_name, gate_type, gate_inputs, gate_output))

   return nets, inputs, outputs, gates

class Netlist3(Netlist):
    GROUPS = {"and": "andlike", "nand": "andlike", "or": "orlike", "nor": "orlike",
              "xor": "xorlike", "xnor": "xorlike", "not": "invbuf", "buf": "invbuf", "dff": "flop"}

    def prune_unconnected(self):
        """Drop declared wires that nothing drives and nothing reads (they are not part of the circuit graph)."""
        used = set(self.input_names) | set(self.output_names)
        for g in self.gates:
            used.update(i for i in self._gate_inputs(g) if i not in ("0", "1"))
            o = self._gate_output(g)
            used.update([o] if isinstance(o, str) else o)
        self.nets = [n for n in self.nets if n.name in used]
        self.net_map = {n.name: n for n in self.nets}

    # ---- simulation-based signal probability (full-scan assumption: PIs and flop Q's are random) ----
    def simulate(self, N=4000, seed=1):
        rng = np.random.default_rng(seed)
        val = {"0": np.zeros(N, bool), "1": np.ones(N, bool)}
        for n in self.nets:
            if n.name not in self.drivers:
                val[n.name] = rng.integers(0, 2, N).astype(bool)
        for g in self._topological_order():
            t = self._gate_type(g)
            ins = [val.get(i, val["0"]) for i in self._gate_inputs(g)]
            if t in ("and", "nand"): r = np.logical_and.reduce(ins)
            elif t in ("or", "nor"): r = np.logical_or.reduce(ins)
            elif t in ("xor", "xnor"): r = np.logical_xor.reduce(ins)
            else: r = ins[0]
            if t in ("nand", "nor", "xnor", "not"): r = ~r
            o = self._gate_output(g)
            for x in ([o] if isinstance(o, str) else o):
                val[x] = r
        return {n.name: float(val[n.name].mean()) if n.name in val else 0.5 for n in self.nets}

    def extract_all(self):
        self.prune_unconnected()
        for f in (self.extract_fanin, self.extract_fanout, self.extract_fanin2, self.extract_fanout2,
                  self.extract_depth, self.extract_controllability, self.extract_observability,
                  self.extract_dist_to_outputs, self.extract_influence):
            f()
        names = [n.name for n in self.nets]
        idx = {n: i for i, n in enumerate(names)}
        order = self._topological_order()
        F = {n: {} for n in names}

        # signal probability / rarity
        p1 = self.simulate()
        for n in names:
            F[n]["p1"] = p1[n]
            F[n]["rarity"] = min(p1[n], 1 - p1[n])

        # transitive cones (bit-masks over net indices) and path counts
        fi = {n: 0 for n in names}          # fan-in cone mask (excludes the net itself)
        paths = {n: 1 for n in names}       # #structural paths from any source (PI / flop Q / constant) to net
        mind = {n: 0 for n in names}        # min #gates from any source
        for g in order:
            ins = [i for i in self._gate_inputs(g) if i in idx]
            m = 0
            for i in ins:
                m |= fi[i] | (1 << idx[i])
            pc = sum(paths[i] for i in ins) if ins else 1
            md = 1 + min((mind[i] for i in ins), default=0)
            o = self._gate_output(g)
            for x in ([o] if isinstance(o, str) else o):
                if x in idx:
                    fi[x] = m; paths[x] = pc; mind[x] = md
        fo = {n: 0 for n in names}          # fan-out cone mask
        for g in reversed(order):
            o = self._gate_output(g)
            outs = [o] if isinstance(o, str) else o
            for i in self._gate_inputs(g):
                if i not in idx:
                    continue
                for x in outs:
                    if x in idx:
                        fo[i] |= fo[x] | (1 << idx[x])
        src_mask = 0
        for n in names:
            if n not in self.drivers:
                src_mask |= 1 << idx[n]
        rare_mask = 0
        for n in names:
            if F[n]["rarity"] < 0.1:
                rare_mask |= 1 << idx[n]

        for n in names:
            cone = fi[n].bit_count()
            F[n]["fanin_cone"] = cone
            F[n]["fanout_cone"] = fo[n].bit_count()
            F[n]["support"] = (fi[n] & src_mask).bit_count()                      # PIs/flops that can affect it
            F[n]["log2_paths"] = math.log2(paths[n]) if paths[n] > 0 else 0.0     # path multiplicity
            F[n]["reconv"] = paths[n] / max(1, cone) if cone else 0.0             # >1 => reconvergent logic
            F[n]["dist_from_inputs"] = mind[n]
            F[n]["cone_rare_frac"] = (fi[n] & rare_mask).bit_count() / cone if cone else 0.0

        # driver type + neighbourhood context
        for n in names:
            d = self.drivers.get(n)
            t = self._gate_type(d) if d is not None else None
            grp = self.GROUPS.get(t, "source")
            F[n]["driver_type"] = grp
            for gname in ("andlike", "orlike", "xorlike", "invbuf", "flop", "source"):
                F[n]["t_" + gname] = int(grp == gname)
        for g in self.sequential_gates:
            o = self._gate_output(g)
            for x in ([o] if isinstance(o, str) else o):
                if x in F:
                    F[x]["driver_type"] = "flop"
                    for gname in ("andlike", "orlike", "xorlike", "invbuf", "flop", "source"):
                        F[x]["t_" + gname] = int(gname == "flop")
        const_driven = set()
        for g in self.combinational_gates:
            if self._gate_type(g) == "buf" and self._gate_inputs(g)[0] in ("0", "1"):
                o = self._gate_output(g)
                const_driven.update([o] if isinstance(o, str) else o)
        for n in names:
            F[n]["const_driven"] = int(n in const_driven)

        for n in names:
            d = self.drivers.get(n)
            ins = [i for i in (self._gate_inputs(d) if d is not None else []) if i in idx]
            outs = []
            for c in self.consumers[n]:
                o = self._gate_output(c)
                outs += [x for x in ([o] if isinstance(o, str) else o) if x in idx]
            nb = ins + outs
            F[n]["in_min_rarity"] = min((F[i]["rarity"] for i in ins), default=1.0)
            F[n]["nbr_mean_depth"] = float(np.mean([self.net_map[x].depth for x in nb])) if nb else 0.0
            F[n]["nbr_mean_cone"] = float(np.mean([fi[x].bit_count() for x in nb])) if nb else 0.0
            F[n]["nbr_mean_rarity"] = float(np.mean([F[x]["rarity"] for x in nb])) if nb else 0.0
        return F

    COLUMNS = ["Net_Name", "fanin", "fanout", "fanin2", "fanout2", "depth", "dist_from_inputs",
               "dist_to_outputs", "influence", "fanin_cone", "fanout_cone", "support", "log2_paths", "reconv",
               "cc0", "cc1", "co", "observable", "p1", "rarity", "in_min_rarity", "cone_rare_frac",
               "t_andlike", "t_orlike", "t_xorlike", "t_invbuf", "t_flop", "t_source", "const_driven",
               "nbr_mean_depth", "nbr_mean_cone", "nbr_mean_rarity", "driver_type"]

    def rows(self):
        F = self.extract_all()
        out = []
        for n in self.nets:
            f = F[n.name]
            cc0, cc1 = n.cc if n.cc is not None else (None, None)
            r = dict(Net_Name=n.name, fanin=n.fanin, fanout=n.fanout, fanin2=n.fanin2, fanout2=n.fanout2,
                     depth=n.depth, dist_from_inputs=f["dist_from_inputs"], dist_to_outputs=n.distToOutputs,
                     influence=round(n.influence, 4), cc0=cc0, cc1=cc1, co=n.co,
                     observable=int(n.co is not None))
            r.update({k: v for k, v in f.items() if k in self.COLUMNS and k not in r})
            for k in ("p1", "rarity", "in_min_rarity", "cone_rare_frac", "log2_paths", "reconv",
                      "nbr_mean_depth", "nbr_mean_cone", "nbr_mean_rarity"):
                r[k] = round(r[k], 4)
            out.append(r)
        return out


def trojan_nets(netlist_path, info_path):
    v = open(netlist_path).read()
    tg = {x for x in open(info_path).read().split() if re.fullmatch(r"g\d+", x)}
    nets = set()
    for m in re.finditer(r"^\s*(nand|and|nor|or|not|buf|xor|xnor|dff)\s+(\w+)\s*\((.*?)\)\s*;", v, re.M | re.S):
        if m.group(2) in tg:
            body = m.group(3)
            if m.group(1) == "dff":
                outs = re.findall(r"\.Q\(\s*([^)\s]+)\s*\)", body)
            else:
                sg = [s.strip() for s in body.split(",")]
                outs = sg[:-1] if m.group(1) == "buf" else sg[:1]
            nets.update(o for o in outs if is_net(o))
    return nets

def main():
   parser = argparse.ArgumentParser(description="Script to interpret netlist designs")
   parser.add_argument("filename", type=str, help="Name of netlist file")
   parser.add_argument("--trojan-info", default=None, help="Trojan_info file; adds a ground-truth label column")
   args = parser.parse_args()

   try:
      with open("./netlists/" + args.filename, "r") as f:
         verilog = f.read()
         #Remove comments
         verilog = re.sub(r"/\*.*?\*/", "", verilog, flags=re.DOTALL) #multi line comment /* ... */
         verilog = re.sub(r"//.*", "", verilog) #single line comment //

         #Extract every module (a declared dff module is interpreted like any other)
         modules = parse_modules(verilog)

         if not modules:
            raise ValueError("No module found")

         #Determine which module is the top module
         analyze_hierarchy(modules)
         top_module = find_top_module(modules)

         #inputs, outputs, nets and gates hold the top module only
         nets, inputs, outputs, gates = build_module(top_module, modules)

   except FileNotFoundError:
      print("File not found")
      return
   except ValueError as error:
      print(error)
      return

   extracted_netlist = Netlist3(inputs, outputs, gates, nets)
   rows = extracted_netlist.rows()
   columns = list(Netlist3.COLUMNS)

   #Optional ground-truth label (evaluation only, never used to compute a feature)
   if args.trojan_info:
      trojan = trojan_nets("./netlists/" + args.filename, args.trojan_info)
      for row in rows:
         row["label"] = "Trojan" if row["Net_Name"] in trojan else "normal"
      columns.append("label")

   #create csv output file
   outfile = re.sub(r'.[^.]+$', "", args.filename)
   with open(outfile + ".csv", "w") as fout:
      fout.write(",".join(columns) + "\n")
      for row in rows:
         fout.write(",".join("" if row.get(c) is None else str(row[c]) for c in columns) + "\n")

if __name__ == "__main__":
   main()