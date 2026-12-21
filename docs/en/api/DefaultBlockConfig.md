# DefaultBlockConfig

## Description

Data structure of the default block layer schedule configuration parameters.

## Header File

[/include/elewise/block/schedule.h](../../../include/elewise/block/schedule.h)

## Data Structure

```Cpp
struct DefaultBlockConfig {
    uint32_t wholeLoop = 0;
    uint32_t tileCnt = 0;
    uint32_t basicNum = 0;
    uint32_t totalElemCnt = 0;
};
```

## Data Structure Members

<table style="undefined;table-layout: fixed; width: 1600px"><colgroup>
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 1000px">
<col style="width: 200px">
</colgroup>
<thead>
  <tr>
    <th>Member</th>
    <th>Type</th>
    <th>Description</th>
    <th>Default Value</th>
  </tr></thead>
<tbody>
  <tr>
    <td>wholeLoop</td>
    <td>uint32_t</td>
    <td>Number of tile block polling times on the current core.</td>
    <td>0</td>
  </tr>
  <tr>
    <td>tileCnt</td>
    <td>uint32_t</td>
    <td>Number of elements contained in the tile block processed in the current polling. When it is a full tile block, the value is 0.</td>
    <td>0</td>
  </tr>
  <tr>
    <td>basicNum</td>
    <td>uint32_t</td>
    <td>Number of elements contained in a full tile block.</td>
    <td>0</td>
  </tr>
  <tr>
    <td>totalElemCnt</td>
    <td>uint32_t</td>
    <td>Total number of elements processed on the current core.</td>
    <td>0</td>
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

    static constexpr Atvoss::Ele::DefaultBlockPolicy<TileShape> blockPolicy{TileShape{}};
    using ArchTag = Atvoss::Arch::DAV_3510;

    using BlockOp = Atvoss::Ele::BlockBuilder<
      AddSubCompute, 
      ArchTag, 
      blockPolicy, 

      // 🔥🔥🔥 Usage example 🔥🔥🔥
      Atvoss::Ele::DefaultBlockConfig
      // 🔥🔥🔥 Usage example 🔥🔥🔥

      >;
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
