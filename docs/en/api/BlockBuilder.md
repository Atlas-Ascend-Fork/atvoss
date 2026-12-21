# BlockBuilder

## Description

Block layer object builder class, which is responsible for creating block layer objects. A block layer object contains the block layer policy and block layer scheduling.

## Header File

[/include/elewise/block/builder.h](../../../include/elewise/block/builder.h)

## Prototype

```Cpp
template <typename Compute, typename ArchTagcfg = Atvoss::Arch::DAV_3510, const auto& Policy = defaultBlockPolicy, 
  typename ScheduleCfg = DefaultBlockConfig, template <typename, const auto&, typename, typename> class Schedule = DefaultBlockSchedule>
class BlockBuilder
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
    <td>Tile layer computation expression graph object type, which is contained by the block layer.</td>
    <td>NA</td>
  </tr>
  <tr>
    <td>ArchTagcfg</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Chip version model configured by the user.</td>
    <td>Atvoss::Arch::DAV_3510</td>
  </tr>
  <tr>
    <td>Policy</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>User static policy type of the block layer.</td>
    <td>DefaultBlockPolicy</td>
  </tr>
  <tr>
    <td>ScheduleCfg</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Block layer scheduling configuration type.</td>
    <td>DefaultBlockConfig</td>
  </tr>
  <tr>
    <td>Schedule</td>
    <td>Template parameter</td>
    <td>Input</td>
    <td>NA</td>
    <td>Block layer scheduling type.</td>
    <td>DefaultBlockSchedule</td>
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
    <td>BlockBuilder</td>
    <td>Returns a block layer object.</td>
  </tr>
</tbody>
</table>

## Constraints

NA

## Examples

```Cpp
template <typename InputDtype, typename OutputDtype>
struct AddSubConfig {
    struct AddSubCompute {
        template <template <typename> class Tensor>
        __host_aicore__ constexpr auto Compute() const
        {
            auto in1 = Atvoss::PlaceHolder<1, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in2 = Atvoss::PlaceHolder<2, Tensor<InputDtype>, Atvoss::ParamUsage::IN>();
            auto in3 = Atvoss::PlaceHolder<3, InputDtype, Atvoss::ParamUsage::IN>();
            auto out = Atvoss::PlaceHolder<4, Tensor<OutputDtype>, Atvoss::ParamUsage::OUT>();
            return (out = in1 + in2 - in3);
        };
    };

    using ArchTag = Atvoss::Arch::DAV_3510;

    // 🔥🔥🔥 Usage example 🔥🔥🔥
    using BlockOp = Atvoss::Ele::BlockBuilder<AddSubCompute, ArchTag>;
    // 🔥🔥🔥 Usage example 🔥🔥🔥

    using KernelOp = Atvoss::Ele::KernelBuilder<BlockOp>;
    using DeviceOp = Atvoss::DeviceAdapter<KernelOp>;
};

template <typename InputDtype, typename OutputDtype>
static void Run() {
    /* ACL init and stream create */
    ...

    Atvoss::Tensor<InputDtype> in1(deviceIn1, {{3, 4, 0, 0, 0, 0, 0, 0}}, 2);
    Atvoss::Tensor<InputDtype> in2(deviceIn2, {{3, 4, 0, 0, 0, 0, 0, 0}}, 2);
    InputDtype in3 = 5.0;
    Atvoss::Tensor<OutputDtype> out(deviceOut, {{3, 4, 0, 0, 0, 0, 0, 0}}, 2);

    auto arguments = Atvoss::ArgumentsBuilder{}.inputOutput(in1, in2, in3, out).attr("dim", 5).build();

    using DeviceOp = typename AddSubConfig<InputDtype, OutputDtype>::DeviceOp;
    DeviceOp deviceOp;
    deviceOp.Run(arguments, stream);
}

int main(int argc, char const* argv[]) {
    Run<float, float>();
    return 0;
}
```
