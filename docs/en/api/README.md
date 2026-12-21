# ATVOSS API List

English | [简体中文](../../zh/api/README.md)

## Based on the ATVOSS architecture layers and template ownership, the APIs available to users are listed in [Table 1](#table_ATVOSS)

**Table 1**  ATVOSS API list
<a name="table_ATVOSS"></a>
<table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
<col style="width: 110px">
<col style="width: 120px">
<col style="width: 160px">
<col style="width: 710px">
<col style="width: 100px">
</colgroup>
<thead>
  <tr>
    <th>Category</th>
    <th>Template</th>
    <th>API</th>
    <th>Description</th>
    <th>Header File</th>
  </tr></thead>
<tbody>
  <tr>
    <td rowspan="3">Input parameter construction</td>
    <td rowspan="3">NA</td>
    <td><a href="./ArgumentsBuilder_inputOutput.md">ArgumentsBuilder::inputOutput</a></td>
    <td>Method for constructing user inputs and outputs</td>
    <td rowspan="3">/include/utils/arguments/arguments.h</td>
  </tr>
  <tr>
    <td><a href="./ArgumentsBuilder_attr.md">ArgumentsBuilder::attr</a></td>
    <td>Method for constructing user attributes</td>
  </tr>
  <tr>
    <td><a href="./ArgumentsBuilderImpl_build.md">ArgumentsBuilderImpl::build</a></td>
    <td>User parameter object generator</td>
  </tr>
  <tr>
    <td rowspan="2">Device layer</td>
    <td rowspan="2">Elewise</td>
    <td><a href="./DeviceAdapter.md">DeviceAdapter</a></td>
    <td>Constructor of the device adaptation layer object</td>
    <td rowspan="2">/include/elewise/device/device_adapter.h</td>
  </tr>
  <tr>
    <td><a href="./DeviceAdapter_Run.md">DeviceAdapter::Run</a></td>
    <td>Main running API of the device adaptation layer</td>
  </tr>
  <tr>
    <td rowspan="6">Kernel layer</td>
    <td rowspan="6">Elewise</td>
    <td><a href="./KernelBuilder.md">KernelBuilder</a></td>
    <td>Constructor of the kernel layer object</td>
    <td rowspan="3">/include/elewise/kernel/builder.h</td>
  </tr>
  <tr>
    <td><a href="./DefaultKernelPolicy.md">DefaultKernelPolicy</a></td>
    <td>Default static policy of the kernel layer</td>
  </tr>
  <tr>
    <td><a href="./DefaultKernelConfig.md">DefaultKernelConfig</a></td>
    <td>Data structure of the default kernel layer schedule configuration parameters</td>
  </tr>
  <tr>
    <td><a href="./DefaultKernelSchedule.md">DefaultKernelSchedule</a></td>
    <td>Default kernel layer schedule policy</td>
    <td rowspan="3">/include/elewise/kernel/schedule.h</td>
  </tr>
  <tr>
    <td><a href="./BaseKernelSchedule_MakeScheduleConfig.md">BaseKernelSchedule::MakeScheduleConfig</a></td>
    <td>Method of the kernel layer schedule base class for generating scheduleCfg configuration information</td>
  </tr>
  <tr>
    <td><a href="./BaseKernelSchedule_Run.md">BaseKernelSchedule::Run</a></td>
    <td>Method of the kernel layer schedule base class for executing the scheduling policy</td>
  </tr>
  <tr>
    <td rowspan="6">Block layer</td>
    <td rowspan="6">Elewise</td>
    <td><a href="./BlockBuilder.md">BlockBuilder</a></td>
    <td>Constructor of the block layer object</td>
    <td rowspan="3">/include/elewise/block/builder.h</td>
  </tr>
  <tr>
    <td><a href="./DefaultBlockPolicy.md">DefaultBlockPolicy</a></td>
    <td>Default static policy of the block layer</td>
  </tr>
  <tr>
    <td><a href="./DefaultBlockConfig.md">DefaultBlockConfig</a></td>
    <td>Data structure of the default block layer schedule configuration parameters</td>
  </tr>
  <tr>
    <td><a href="./DefaultBlockSchedule.md">DefaultBlockSchedule</a></td>
    <td>Default block layer schedule policy</td>
    <td rowspan="3">/include/elewise/block/schedule.h</td>
  </tr>
  <tr>
    <td><a href="./BaseBlockSchedule_MakeScheduleConfig.md">BaseBlockSchedule::MakeScheduleConfig</a></td>
    <td>Method of the block layer schedule base class for generating scheduleCfg configuration information</td>
  </tr>
  <tr>
    <td><a href="./BaseBlockSchedule_Run.md">BaseBlockSchedule::Run</a></td>
    <td>Method of the block layer schedule base class for executing the scheduling policy</td>
  </tr>
  <tr>
    <td rowspan="7">Compute layer</td>
    <td rowspan="7">NA</td>
    <td><a href="./Compute.md">Compute</a></td>
    <td>Static configuration for users to express Compute operation logic</td>
    <td>NA</td>
  </tr>
  <tr>
    <td><a href="./PlaceHolder.md">PlaceHolder</a></td>
    <td>Function for defining parameter objects in Compute expressions</td>
    <td rowspan="6">/include/expression/expr_template.h</td>
  </tr>
  <tr>
    <td><a href="./PlaceHolderTmpLike.md">PlaceHolderTmpLike</a></td>
    <td>Function for defining temporary objects in Compute expressions</td>
  </tr>
  <tr>
    <td><a href="./ParamUsage.md">ParamUsage</a></td>
    <td>Specifies the data flow direction of a parameter</td>
  </tr>
  <tr>
    <td><a href="./UnaryOp.md">UnaryOp</a></td>
    <td>Unary operator</td>
  </tr>
  <tr>
    <td><a href="./BinaryOp.md">BinaryOp</a></td>
    <td>Binary operator</td>
  </tr>
  <tr>
    <td><a href="./TernaryOp.md">TernaryOp</a></td>
    <td>Ternary operator</td>
  </tr>
</tbody>
</table>

## To make it easy for users to express compute operation logic, the operator APIs are listed in [Table 2](#table_Operator)

**Table 2**  Operator API list
<a name="table_Operator"></a>
<table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
<col style="width: 200px">
<col style="width: 1000px">
</colgroup>
<thead>
  <tr>
    <th>Operator</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td><a href="./Add.md">+</a></td>
    <td>Addition</td>
  </tr>
  <tr>
    <td><a href="./Sub.md">-</a></td>
    <td>Subtraction</td>
  </tr>
  <tr>
    <td><a href="./Mul.md">*</a></td>
    <td>Multiplication</td>
  </tr>
  <tr>
    <td><a href="./Div.md">/</a></td>
    <td>Division</td>
  </tr>
  <tr>
    <td><a href="./Exp.md">Exp</a></td>
    <td>Exponential operation with the natural constant e as the base</td>
  </tr>
  <tr>
    <td><a href="./Power.md">Power</a></td>
    <td>Power operation</td>
  </tr>
  <tr>
    <td><a href="./Sqrt.md">Sqrt</a></td>
    <td>Square root operation</td>
  </tr>
  <tr>
    <td><a href="./Cast.md">Cast</a></td>
    <td>Data type conversion operation</td>
  </tr>
  <tr>
    <td><a href="./Abs.md">Abs</a></td>
    <td>Absolute value operation</td>
  </tr>
</tbody>
</table>
