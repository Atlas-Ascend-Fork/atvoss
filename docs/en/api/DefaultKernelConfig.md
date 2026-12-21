# DefaultKernelConfig

## Description

Data structure of the default kernel layer schedule configuration parameters.

## Header File

[/include/elewise/kernel/builder.h](../../../include/elewise/kernel/builder.h)

## Data Structure

```Cpp
struct DefaultKernelConfig {
    uint32_t blockNum = 1;
    uint64_t unitNumPerCore = 0;
    uint64_t moreUnitCoreNum = 0;
    uint64_t tailNum = 0;
    uint64_t unitNum = 1;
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
    <td>blockNum</td>
    <td>uint32_t</td>
    <td>Number of enabled cores.</td>
    <td>1</td>
  </tr>
  <tr>
    <td>unitNumPerCore</td>
    <td>uint64_t</td>
    <td>Average number of basic blocks processed by each core.</td>
    <td>0</td>
  </tr>
  <tr>
    <td>moreUnitCoreNum</td>
    <td>uint64_t</td>
    <td>Number of cores that need to process the additional basic blocks after the cores are evenly divided.</td>
    <td>0</td>
  </tr>
  <tr>
    <td>tailNum</td>
    <td>uint64_t</td>
    <td>Number of tail block elements to be processed by the last core.</td>
    <td>0</td>
  </tr>
  <tr>
    <td>unitNum</td>
    <td>uint64_t</td>
    <td>Number of elements in a basic block.</td>
    <td>1</td>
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

    static constexpr Atvoss::Ele::DefaultKernelPolicy kernelPolicy{Atvoss::Ele::DefaultSegmentPolicy::UniformSegment};
    using ArchTag = Atvoss::Arch::DAV_3510;
    using BlockOp = Atvoss::Ele::BlockBuilder<AddSubCompute, ArchTag>;
    using KernelOp = Atvoss::Ele::KernelBuilder<
      BlockOp, 
      kernelPolicy,

      // 🔥🔥🔥 Usage example 🔥🔥🔥
      Atvoss::Ele::DefaultKernelConfig
      // 🔥🔥🔥 Usage example 🔥🔥🔥

      >;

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
