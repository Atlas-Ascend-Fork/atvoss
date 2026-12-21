# BaseKernelSchedule::MakeScheduleConfig

## Description

Kernel layer schedule base class. Both the default scheduling policy and user-defined scheduling policies must inherit from this class. The MakeScheduleConfig base class API generates scheduleCfg configuration information based on the passed-in parameter information.

## Header File

[/include/elewise/kernel/schedule.h](../../../include/elewise/kernel/schedule.h)

## Prototype

```Cpp
template <typename BlockOp, const auto &Policy, typename ScheduleCfg>
class BaseKernelSchedule {
    template<typename Args>
    static bool MakeScheduleConfig(const Args& arguments, ScheduleCfg &kernelParam)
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
    <td>BlockOp</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Block layer object type, which is contained by the kernel layer.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>Policy</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>User static policy type of the kernel layer.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>ScheduleCfg</td>
    <td>Template parameter</td>
    <td>Output</td>
    <td>NA</td>
    <td>Kernel layer scheduling configuration type.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>Args</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>User input parameter list. The type is instantiated based on the parameters passed in by the user.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>arguments</td>
    <td>Function parameter</td>
    <td>Input</td>
    <td>Args</td>
    <td>User input parameter list.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>kernelParam</td>
    <td>Function parameter</td>
    <td>Output</td>
    <td>ScheduleCfg</td>
    <td>Kernel layer schedule configuration parameter.</td>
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
    <td>bool</td>
    <td>Whether the scheduleCfg configuration information is generated successfully. true: success, false: failure.</td>
  </tr>
</tbody>
</table>

## Constraints

NA

## Examples

None
