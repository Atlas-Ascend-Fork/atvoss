# BaseBlockSchedule::Run

## Description

Block layer schedule base class. Both the default scheduling policy and user-defined scheduling policies must inherit from this class. The Run base class API executes the scheduling policy.

## Header File

[/include/elewise/block/schedule.h](../../../include/elewise/block/schedule.h)

## Prototype

```Cpp
template <typename Compute, const auto& Policy, typename ScheduleCfg, typename ArchTagCfg=void>
class BaseBlockSchedule {
    template <typename ArgTup>
    __aicore__ inline void Run(ScheduleCfg& cfg, ArgTup& argTuple)
}
```

## Parameters

<table style="undefined;table-layout: fixed; width: 1300px"><colgroup>
<col style="width: 150px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 600px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Input/Output</th>
    <th>Data Type</th>
    <th>Description</th>
    <th>Default Value</th>
  </tr></thead>
<tbody>
  <tr>
    <td>Compute</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Tile layer computation expression graph object type, which is contained by the kernel layer.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>Policy</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>User static policy type of the block layer.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>ScheduleCfg</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Block layer scheduling configuration type.</td>
    <td>void</td>
  </tr>
  <tr>
    <td>ArchTagCfg</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Chip version model configured by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>ArgTup</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>User input parameter list. The type is instantiated based on the parameters passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>cfg</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>ScheduleCfg</td>
    <td>User-defined schedule configuration.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>argTuple</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>ArgTup</td>
    <td>User input parameter list.</td>
    <td>NA</td>
  </tr>
</tbody>
</table>

## Return Value

<table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
<col style="width: 200px">
<col style="width: 1000px">
</colgroup>
<thead>
  <tr>
    <th>Return Value Type</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>void</td>
    <td>NA</td>
  </tr>
</tbody>
</table>

## Constraints

NA

## Examples

None
